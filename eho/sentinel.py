"""Sentinel (v0.8): detect that the model no longer works for THIS patient when the inputs look the same.

If the shift is only in the hidden parameters, p(x) does not change and no label-free detector can
separate it: an AUROC ≈ 0.5 is an identifiability result, not a defect. Organisms solve it by
comparing what they predict with what happens, and by acting to obtain the most useful observation.

1. Normalized surprise (acetylcholine / noradrenaline; Yu and Dayan, Neuron 2005). ACh signals the
   EXPECTED uncertainty; NE, the UNEXPECTED one. A large error where the model already expected error
   should not alarm; the same error where it expected to be right, should:
        z_i = mean_D |ȳ_i - y_i| / s  /  sqrt( mean_D (σ_agents,i / s)² + s0² )
   ȳ_i is the colony's prediction leaving i out (the other examples of the episode as context),
   σ_agents,i the spread between agents (expected epistemic uncertainty) and s0 the aleatoric floor.
2. Two different procedures, with different guarantees (v0.9.3):
   a) PER-PATIENT ALARM (`patient_alarms`): conformal p-value of the patient's mean surprise against
      calibration patients. Marginal guarantee under exchangeability of patients:
      P(alarm | known patient) ≤ α. It is the only guarantee the code can claim.
   b) Accumulated evidence (`log_martingale`): S_n = Π_i mix_ε ε p_i^(ε-1) (power martingale of
      Vovk et al.). HERE IT IS ONLY A SCORE, WITH NO GUARANTEE: the p_i share the same fixed calibration
      set and a patient's samples share hidden parameters, so they are not conditionally valid and
      Ville's inequality does not apply. Do not claim "anytime" false-alarm control with it (on blood
      it gave 0-12.5 % with α = 5 %).
3. Comparison with adaptation (E. coli chemotaxis; Alon et al., Nature 1999): `adaptive` accumulates
   log z against a moving average of its own level, so that it responds to changes and not to the baseline.
4. Active probing (electric fish, bats): `choose_probe` picks which k samples of a patient are worth
   measuring, those with the largest disagreement between agents (no labels), where a different θ would
   show the most.
"""
import math

import torch

from .domains.base import subset
from ._compat import SpanishAliases

EPS_GRID = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


@torch.no_grad()
def loo_predictions(agents, ds, k: int | None = 2, seed: int = 0, idx=None):
    """Prediction of each sample with k OTHER samples of the same episode as context, for each agent.
    idx: samples allowed as context and as target (e.g. those chosen by probing).
    k=None (v0.9): context = ALL other allowed samples of the episode, in a single pass per
    agent (masked episodic read); A passes instead of A·B.
    Returns P [A, B, D] (NaN outside idx) and Y [B, D]."""
    g = torch.Generator().manual_seed(seed)
    B, D = ds["scalars"].shape
    if k is None:
        sel = torch.arange(B) if idx is None else torch.as_tensor(idx).sort().values
        sub = subset(ds, sel)
        P = torch.full((len(agents), B, D), float("nan"))
        for a, m in enumerate(agents):
            m.eval()
            for i in range(0, sel.numel(), 256):               # episodes are contiguous
                j = min(i + 256, sel.numel())
                while j < sel.numel() and sub["episode"][j] == sub["episode"][j - 1]:
                    j += 1
                if i >= j:
                    continue
                part = subset(sub, torch.arange(i, j))
                P[a, sel[i:j]] = m(part, episodic_self=m.memory is not None)["scalars"].cpu()
        return P, ds["scalars"].float()
    allowed = torch.zeros(B, dtype=torch.bool)
    allowed[idx if idx is not None else torch.arange(B)] = True
    P = torch.full((len(agents), B, D), float("nan"))
    for e in ds["episode"].unique():
        ids = torch.nonzero((ds["episode"] == e) & allowed).flatten()
        for i in ids:
            others = ids[ids != i]
            c = others[torch.randperm(others.numel(), generator=g)[:k]]
            one = subset(ds, i.view(1))
            ctx = subset(ds, c) if c.numel() else None
            for a, m in enumerate(agents):
                m.eval()
                P[a, i] = m(one, context=ctx if m.memory is not None else None)["scalars"].cpu()[0]
    return P, ds["scalars"].float()


def agents_fingerprint(agents, protocol=None) -> str:
    """SHA-256 of the agents' COMPLETE state (v0.9.5): name, shape, dtype and content of every
    parameter and every buffer (memories, abundances), plus the usage protocol. The previous version
    (count, sum and sum of squares) did not change when weights were permuted and did not see the buffers."""
    import hashlib
    h = hashlib.sha256()
    for i, a in enumerate(agents):
        for k, v in a.state_dict().items():
            t = v.detach().cpu().contiguous()
            h.update(f"{i}|{k}|{tuple(t.shape)}|{t.dtype}".encode())
            h.update(t.numpy().tobytes())
    h.update(repr(protocol).encode())
    return h.hexdigest()


class Sentinel(SpanishAliases):
    def __init__(self, agents, scale, k: int | None = None, alpha: float = 0.05, tau_adapt: float = 5.0):
        self.agents, self.scale, self.k, self.alpha, self.tau_adapt = agents, scale.float(), k, alpha, tau_adapt
        self.cal = None
        self.s0 = None

    def _z(self, P, Y):
        ok = ~torch.isnan(P[0, :, 0])
        mean, sd = P.nanmean(0), torch.nan_to_num(P, nan=0.0).std(0)
        e = ((mean - Y).abs() / self.scale).mean(-1)
        u2 = ((sd / self.scale) ** 2).mean(-1)
        z = e / torch.sqrt(u2 + self.s0 ** 2)
        return torch.where(ok, z, torch.full_like(z, float("nan")))

    def fit(self, calib, seed: int = 0, reference=None, probe: dict | None = None):
        """Calibration with episodes from the known domain (different from the training ones).

        v0.9.4, three conditions for the per-patient p-value to be valid:
        1. The surprise function is FROZEN before calibrating: s0 is estimated with `reference` (other
           patients). If not given, a third of `calib` is set aside for s0 and the rest is used to calibrate.
           Previously s0 came from the same calibration patients, and their scores were not symmetric
           with those of a new patient.
        2. Same measurement protocol in calibration and in use: `probe` = {"n": 3, "random": False}
           fixes which samples of each patient are used; `patient_pvalues` applies the same one.
        3. The calibration is bound to the agents' version (fingerprint); if they change, recalibrate."""
        eps = calib["episode"].unique()
        if reference is None:
            n_ref = max(1, eps.numel() // 3)
            ref_mask = torch.isin(calib["episode"], eps[:n_ref])
            reference, calib = subset(calib, torch.nonzero(ref_mask).flatten()), subset(calib, torch.nonzero(~ref_mask).flatten())
        self.probe = dict(probe) if probe else None
        Pr, Yr = loo_predictions(self.agents, reference, self.k, seed, self._idx(reference, seed))
        e = ((Pr.nanmean(0) - Yr).abs() / self.scale).mean(-1)
        self.s0 = float(e[~torch.isnan(e)].median().clamp(min=1e-6))
        self.fingerprint = agents_fingerprint(self.agents, self._protocol())
        P, Y = loo_predictions(self.agents, calib, self.k, seed, self._idx(calib, seed))
        z = self._z(P, Y)
        self.cal = z[~torch.isnan(z)].sort().values
        # v0.9.2: PER-PATIENT calibration. A patient's samples share hidden parameters and
        # are not independent, so the per-sample martingale does not guarantee α per patient (on blood
        # it gave 0-12.5 % false alarms). Patients are exchangeable with each other: the statistic
        # is the patient's mean surprise and its conformal p-value is computed against the calibration
        # patients. P(p ≤ α | known patient) ≤ α exactly (≥ 1/α - 1 patients are needed).
        means = torch.stack([z[calib["episode"] == e].nanmean() for e in calib["episode"].unique()])
        # v0.9.7: a calibration patient with no valid measurement contributes nothing: it is excluded
        # (a NaN in the calibration corrupted the conformal rank)
        self.cal_ep = means[~torch.isnan(means)].sort().values
        self.n_calibration_discarded = int(torch.isnan(means).sum())
        return self

    def _idx(self, ds, seed=0):
        if not getattr(self, "probe", None):
            return None
        return choose_probe(self.agents, ds, self.probe["n"], self.scale, seed=seed,
                             random=self.probe.get("random", False))

    def _protocol(self):
        return {"k": self.k, "probe": getattr(self, "probe", None), "alpha": self.alpha}

    def current(self) -> bool:
        return getattr(self, "fingerprint", None) == agents_fingerprint(self.agents, self._protocol())

    def patient_pvalues(self, ds, seed: int = 0):
        """Conformal p-value per patient (mean surprise against the calibration patients), with the
        SAME measurement protocol used for calibration. Fails if the agents changed."""
        if not self.current():
            raise RuntimeError("Sentinel: the agents changed since calibration; call fit() again")
        ne, _, eps = self.episode_scores(ds, self._idx(ds, seed), seed)
        n = self.cal_ep.numel()
        ge = n - torch.searchsorted(self.cal_ep, torch.nan_to_num(ne, nan=0.0), right=False)
        p = (ge.float() + 1.0) / (n + 1.0)
        return torch.where(torch.isnan(ne), torch.full_like(p, float("nan")), p), eps   # NaN = no evidence

    def patient_alarms(self, ds, seed: int = 0):
        p, eps = self.patient_pvalues(ds, seed)
        return p <= self.alpha, eps                      # NaN <= α is False: no evidence, no alarm

    def patient_states(self, ds, seed: int = 0):
        """Three states per patient (v0.9.7): "compatible" with what is known, "out_of_distribution" (alarm) or
        "insufficient_evidence" (no valid measurement). Missing data is neither normality nor anomaly."""
        p, eps = self.patient_pvalues(ds, seed)
        return ["insufficient_evidence" if x != x else ("out_of_distribution" if x <= self.alpha else "compatible")
                for x in p.tolist()], eps

    @staticmethod
    def threshold_at_false_alarm(scores_known: torch.Tensor, alpha: float) -> float:
        """Conformal threshold of any detector (higher = more anomalous) for a false-alarm rate
        α on known patients: the ⌈(n+1)(1-α)⌉-th value. To compare detectors (sentinel,
        CUSUM, ...) ALL of them must be set to the same false-alarm rate and then power is measured."""
        import math
        s = scores_known[~torch.isnan(scores_known)].sort().values
        k = math.ceil((s.numel() + 1) * (1 - alpha))
        return float("inf") if k > s.numel() else float(s[k - 1])

    def scores(self, ds, idx=None, seed: int = 0):
        """Normalized surprise z per sample (NaN for those not in idx)."""
        P, Y = loo_predictions(self.agents, ds, self.k, seed, idx)
        return self._z(P, Y)

    def pvalues(self, z):
        n = self.cal.numel()
        ge = n - torch.searchsorted(self.cal, z, right=False)
        return (ge.float() + 1.0) / (n + 1.0)

    def log_martingale(self, z):
        """log S_n (uniform mixture of power martingales) along the sequence z."""
        z = z[~torch.isnan(z)]
        if z.numel() == 0:
            return torch.zeros(0)
        p = self.pvalues(z).double()
        logs = torch.stack([torch.cumsum(math.log(e) + (e - 1) * p.log(), 0) for e in EPS_GRID])
        return (torch.logsumexp(logs, 0) - math.log(len(EPS_GRID))).float()

    def alarm(self, z):
        """Index of the first time the accumulated evidence exceeds 1/α, or None.
        Heuristic: no false-alarm guarantee (see the header). To decide, use patient_alarms."""
        lm = self.log_martingale(z)
        hit = torch.nonzero(lm >= math.log(1.0 / self.alpha)).flatten()
        return int(hit[0]) if hit.numel() else None

    def cusum(self, z, kappa: float = 0.5):
        """Classic baseline (Page, 1954): one-sided CUSUM on log z standardized with the calibration.
        S_t = max(0, S_{t-1} + u_t - κ). Returns the maximum of S along the sequence.
        Two conditions to use it properly: (1) z must come in a physically meaningful order (time or
        position); on an arbitrary order it does not detect a regime change, it only accumulates; (2) its
        threshold must be set with `threshold_at_false_alarm` at the same α as the other detectors."""
        z = z[~torch.isnan(z)].clamp(min=1e-6).log()
        lc = self.cal.clamp(min=1e-6).log()
        u = (z - lc.mean()) / lc.std().clamp(min=1e-6)
        s, best = 0.0, 0.0
        for v in u.tolist():
            s = max(0.0, s + v - kappa)
            best = max(best, s)
        return best

    def adaptive(self, z):
        """Relative response log z_t - log m_t with m adapting to its own level (integral feedback)."""
        z = z[~torch.isnan(z)].clamp(min=1e-6)
        m, out = float(self.cal.median()), []
        for v in z.tolist():
            out.append(math.log(v) - math.log(m))
            m += (v - m) / self.tau_adapt
        return torch.tensor(out)

    def episode_scores(self, ds, idx=None, seed: int = 0):
        """Per episode: mean surprise (NE) and log of the conformal e-value of its samples."""
        z = self.scores(ds, idx, seed)
        eps = ds["episode"].unique()
        ne, lm = [], []
        for e in eps:
            ze = z[ds["episode"] == e]
            ze = ze[~torch.isnan(ze)]
            ne.append(ze.mean() if ze.numel() else torch.tensor(float("nan")))
            l = self.log_martingale(ze)
            lm.append(l[-1] if l.numel() else torch.tensor(0.0))
        return torch.stack(ne), torch.stack(lm), eps


@torch.no_grad()
def choose_probe(agents, ds, n: int, scale=None, seed: int = 0, random: bool = False):
    """Indices of the n samples of each episode worth measuring (without using labels).
    Active probing: those with the largest disagreement between agents. random=True: the baseline."""
    g = torch.Generator().manual_seed(seed)
    if not random:
        P = torch.stack([a.eval()(ds)["scalars"].cpu() for a in agents])
        v = (P / (scale if scale is not None else 1.0)).var(0).mean(-1)
    out = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        if random:
            out.append(ids[torch.randperm(ids.numel(), generator=g)[:n]])
        else:
            out.append(ids[v[ids].topk(min(n, ids.numel())).indices])
    return torch.cat(out)
