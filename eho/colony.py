"""Colony: collective decisions among several models, like a swarm of bees.

Nest-site selection model (Seeley et al., Science 2012; Pais et al., PLoS ONE 2013;
Reina et al., best-of-N). Ψ_i = fraction of scouts committed to option i,
Ψ_U = 1 - Σ Ψ_j the uncommitted ones:

    dΨ_i/dt = γ_i Ψ_U  -  α_i Ψ_i  +  ρ_i Ψ_U Ψ_i  -  σ Ψ_i Σ_{j≠i} Ψ_j
              discovery       abandonment  recruitment   cross-inhibition

with γ_i, ρ_i ∝ value v_i and α_i ∝ 1 - v_i. A decision is made when an option reaches the
quorum q (consensus is not needed). If none reaches it within the maximum time, the
colony ABSTAINS. The rule is value-sensitive: if all options are bad,
it does not commit.

Here each "scout" belongs to an agent (an EHO). Each agent evaluates the options
on its own; an agent's scouts discover and recruit according to the valuation of
THEIR agent. So the decision emerges from independent evaluations, not from copying.
"""
from dataclasses import dataclass
import torch
from ._compat import SpanishAliases


@dataclass
class Decision:
    choice: int | None            # index of the chosen option, or None if it abstains
    support: torch.Tensor          # final Ψ per option
    time: float                    # time to quorum (or the maximum)
    trajectory: torch.Tensor       # Ψ over time [T, O]


class BeeColony(SpanishAliases):
    def __init__(self, quorum: float = 0.5, gamma: float = 0.5, rho: float = 2.0, alpha: float = 0.5,
                 sigma: float = 2.0, dt: float = 0.02, t_max: float = 30.0, min_value: float = 0.0,
                 noise: float = 0.02, seed: int = 0, gamma_min: float = 0.0):
        """noise: fluctuation of the scouts. It breaks ties between equally GOOD options
        (with strong cross-inhibition the symmetric tie is unstable), but it is not enough to
        commit to bad options: abstention due to low value is preserved."""
        self.quorum, self.gamma, self.rho, self.alpha, self.sigma = quorum, gamma, rho, alpha, sigma
        self.dt, self.t_max, self.min_value, self.noise = dt, t_max, min_value, noise
        # v0.8: minimum spontaneous discovery (Seeley et al. 2012): scouts never stop discovering
        # entirely, so the colony does not stay still when everything has low value (cold start)
        self.gamma_min = gamma_min
        self.seed = seed

    def decide(self, values: torch.Tensor, weights: torch.Tensor | None = None) -> Decision:
        """values [A, O] in [0, 1]: each agent's valuation of each option.

        weights [A] (optional): fraction of scouts of each agent (e.g. its reliability).
        Mean-field dynamics per agent: Ψ_{a,i} with rates that depend on v_{a,i};
        cross-inhibition and quorum are computed over the whole colony.
        """
        # v0.9.4: new generator on every call. With a persistent one, the support of a query depended
        # on how many queries had been made before and in what order.
        gen = torch.Generator().manual_seed(self.seed)
        V = values.clamp(0, 1).double()
        A, O = V.shape
        w = (torch.full((A,), 1.0 / A) if weights is None else weights / weights.sum()).double()
        V = torch.where(V < self.min_value, torch.zeros_like(V), V)
        Psi = torch.zeros(A, O, dtype=torch.float64)                   # committed, per agent
        traj, t = [], 0.0
        while t < self.t_max:
            tot = (w.unsqueeze(-1) * Psi).sum(0)                          # Ψ_i of the colony
            U = 1.0 - Psi.sum(-1, keepdim=True)                           # agent's uncommitted scouts
            others = tot.sum() - tot                                      # Σ_{j≠i} Ψ_j
            dPsi = (torch.clamp(self.gamma * V, min=self.gamma_min) * U - self.alpha * (1 - V) * Psi
                    + self.rho * V * U * tot.unsqueeze(0) - self.sigma * Psi * others.unsqueeze(0))
            eta = self.noise * (self.dt ** 0.5) * torch.randn(Psi.shape, generator=gen, dtype=torch.float64)
            Psi = (Psi + self.dt * dPsi + eta * Psi.clamp(min=1e-3).sqrt()).clamp(min=0.0)
            Psi = Psi / Psi.sum(-1, keepdim=True).clamp(min=1.0)          # Σ_i Ψ_{a,i} ≤ 1
            tot = (w.unsqueeze(-1) * Psi).sum(0)
            traj.append(tot.clone())
            t += self.dt
            if tot.max() >= self.quorum:
                return Decision(int(tot.argmax()), tot, t, torch.stack(traj))
            # v0.9: if the deterministic drift is already zero and the support is far from the quorum, further
            # integration only wastes time (before: 1,500 steps for every abstained sample).
            # Criterion: the support did not change by more than 0.01 in 2 time units and not even the sum of
            # all supports would reach the quorum (a tie between good options is NOT cut: the noise breaks it)
            lag = int(round(2.0 / self.dt))
            if len(traj) > 2 * lag and len(traj) % lag == 0 and float(tot.sum()) < 0.8 * self.quorum \
                    and float((tot - traj[-lag]).abs().max()) < 0.01:
                break
        return Decision(None, tot, t, torch.stack(traj))


def cluster_options(preds: torch.Tensor, scale):
    """Groups compatible predictions (scaled distance < 1) into distinct options.

    preds [A, D] -> centers [O, D]. Greedy clustering in order; sufficient for few agents.
    """
    centers, members = [], []
    for a in range(preds.shape[0]):
        for o, c in enumerate(centers):
            if (((preds[a] - c) / scale) ** 2).sum().sqrt() < 1.0:
                members[o].append(a)
                centers[o] = preds[members[o]].mean(0)
                break
        else:
            centers.append(preds[a].clone())
            members.append([a])
    return torch.stack(centers), members


def agreement_values(preds: torch.Tensor, centers: torch.Tensor, scale, conf: torch.Tensor | None = None):
    """v_{a,o} = exp(-||p_a - c_o||² / (2 s²)) · conf_a : how much agent a supports option o. [A, O]."""
    d2 = (((preds.unsqueeze(1) - centers.unsqueeze(0)) / scale) ** 2).sum(-1)
    v = torch.exp(-0.5 * d2)
    if conf is not None:
        v = v * conf.clamp(0, 1).unsqueeze(-1)
    return v


def colony_predict(preds: torch.Tensor, scale, colony: BeeColony | None = None, conf=None, mode: str = "winner"):
    """Collective prediction per sample. preds [A, B, D]; scale: tolerance per dimension.

    Compatible predictions are grouped into options; each agent supports the options
    close to its own prediction. If an option reaches the quorum, the prediction is its
    center; if not, the sample is in abstention (the mean is returned only as a reference).
    mode: "winner" (center of the option with the most support), "mean" (mean of the agents) or
    "weighted" (mean weighted by the inspection confidence).
    Returns (prediction [B, D], accepted [B] bool, winning support [B]).
    """
    colony = colony or BeeColony()
    A, B, D = preds.shape
    out = preds.mean(0).clone()
    accepted = torch.zeros(B, dtype=torch.bool)
    support = torch.zeros(B)
    for b in range(B):
        centers, _ = cluster_options(preds[:, b], scale)
        c = None if conf is None else conf[:, b]
        dec = colony.decide(agreement_values(preds[:, b], centers, scale, c))
        winner = int(dec.support.argmax())
        support[b] = float(dec.support[winner])
        accepted[b] = dec.choice is not None
        # v0.9.4: the winner of the dynamics and reaching the quorum are different things. Up to
        # v0.9.3 the prediction only changed if there was a quorum; the calibrated predictor uses quorum 1.01
        # (so that the dynamics runs to completion), so it ALWAYS returned the mean of the agents.
        if mode == "winner":
            out[b] = centers[winner]
        elif mode == "weighted" and c is not None and float(c.sum()) > 0:
            w = c.clamp(0, 1) / c.clamp(0, 1).sum()
            out[b] = (w.unsqueeze(-1) * preds[:, b]).sum(0)
        elif mode not in ("mean", "winner", "weighted"):
            raise ValueError(f"unknown prediction mode: {mode}")
    return out, accepted, support


def urgency_sigma(used: float, total: float, sigma0: float = 1.0, sigma_max: float = 6.0) -> float:
    """Cross-inhibition that grows with the budget spent (v0.8; Pais et al., PLoS ONE 2013:
    a larger σ breaks the tie between nearly equal options sooner). At first similar options
    coexist (avoids committing to the first one); at the end the decision is forced (avoids deadlock)."""
    f = min(max(used / max(total, 1e-9), 0.0), 1.0)
    return sigma0 + (sigma_max - sigma0) * f


def colony_select(scores: torch.Tensor, colony: BeeColony | None = None, top: int = 3, normalize: bool = True):
    """Choose the next experiment. scores [A, C] (higher = better) from each agent.

    normalize=True: they are rescaled to [0, 1] with the joint scale (relative value).
    normalize=False: the values are already on an absolute scale [0, 1] (e.g. InformationValue);
    this way the colony can abstain when no candidate is worth it.
    The colony is run on the `top` candidates with the highest mean valuation (default 3).
    With 6 or 8 nearly equally good options, cross-inhibition suppresses all of them and the colony
    deadlocks (max Ψ ≈ 0.1; verified). Bees avoid this because scouts discover
    few sites at a time; here, the colony decides among the few best of each round.
    Returns (candidate index or None, decision).
    """
    colony = colony or BeeColony(sigma=4.0, t_max=60.0, noise=0.05)
    if normalize:
        lo, hi = scores.min(), scores.max()
        V = (scores - lo) / (hi - lo).clamp(min=1e-12)
    else:
        V = scores.clamp(0, 1)
    idx = V.mean(0).topk(min(top, V.shape[1])).indices
    dec = colony.decide(V[:, idx])
    return (int(idx[dec.choice]) if dec.choice is not None else None), dec


class ColonyPredictor(SpanishAliases):
    """Colony with a CALIBRATED quorum.

    The bee dynamics runs until the maximum time and returns the final support of the winning
    option (max Ψ). On validation, the support threshold that achieves a target coverage
    (or a maximum error on the accepted samples) is chosen. This way the quorum is no longer a
    fixed number and adapts to how well the agents know each other.

    Each agent's confidence comes from "inspecting the site": its error when predicting the
    labeled examples of the context (conf = exp(-error / (2 τ)), τ = median on validation).
    """

    def __init__(self, scale, colony: BeeColony | None = None, mode: str = "mean"):
        self.mode = mode
        self.fail_scale = None            # absolute tolerance per output (None = use the scale)
        self.scale = scale
        self.colony = colony or BeeColony(quorum=1.01)        # never stops early: final support
        self.tau = None
        self.threshold = 0.0

    def confidence(self, ctx_err):
        return torch.exp(-ctx_err / (2 * self.tau))

    def _run(self, preds, ctx_err):
        conf = None if (ctx_err is None or self.tau is None) else self.confidence(ctx_err)
        return colony_predict(preds, self.scale, self.colony, conf=conf, mode=getattr(self, "mode", "mean"))

    def fit(self, preds, y, ctx_err=None, target_coverage: float | None = 0.8, max_error: float | None = None,
            method: str = "coverage", risk: float = 0.1, delta: float = 0.1, tolerance: float = 1.0,
            calib=None):
        """preds [A,B,D], y [B,D], ctx_err [A,B]. Chooses τ and the support threshold.

        method="coverage": threshold = quantile of the support for the target coverage (v0.3-v0.6).
        method="ltt": Learn-then-Test (Angelopoulos, Bates et al. 2021). Finite-sample guarantee:
            with probability ≥ 1 - δ over the calibration set,
                P( scaled error > tolerance  |  the colony accepts ) ≤ risk.
            For the guarantee to hold, τ and the scale must be estimated with data DIFFERENT from those
            used to choose the threshold: pass calib=(preds_c, y_c, ctx_err_c) with other episodes.
        """
        if ctx_err is not None:
            self.tau = ctx_err.median(1).values.clamp(min=1e-6).unsqueeze(-1)
        if method == "ltt":
            if calib is None:                       # v0.9.3: independent calibration is mandatory
                raise ValueError("LTT requires calib=(preds, y, ctx_err) with episodes independent of "
                                 "those used for the scale and τ; without them the guarantee is not valid")
            # threshold grid fixed BEFORE seeing the calibration, with the support of the first set
            pred0, _, sup0 = self._run(preds, ctx_err)
            fs = getattr(self, "fail_scale", None)
            fs = self.scale if fs is None else fs              # v0.10: absolute tolerance if it was set
            e0 = ((pred0 - y).abs() / fs).mean(-1)
            fail0 = (e0 > tolerance) | ~torch.isfinite(e0)     # v0.12.2: a non-finite error is a failure
            preds, y, ctx_err = calib
            pred, _, support = self._run(preds, ctx_err)
            err = ((pred - y).abs() / fs).mean(-1)
            grid = ltt_grid(sup0, support.numel(), risk, delta, reference_fail=fail0)
            self.threshold, self.ltt_info = ltt_threshold(support, (err > tolerance) | ~torch.isfinite(err),
                                                          risk, delta, grid=grid)
            self.method, self.risk, self.delta, self.tolerance = "ltt", risk, delta, tolerance
            return self
        self.method = "coverage"
        pred, _, support = self._run(preds, ctx_err)
        err = ((pred - y).abs() / self.scale).mean(-1)
        if max_error is not None:
            # the lowest threshold whose mean error on the accepted samples does not exceed max_error
            order = support.argsort(descending=True)
            cum = err[order].cumsum(0) / torch.arange(1, err.numel() + 1)
            ok = torch.nonzero(cum <= max_error).flatten()
            self.threshold = float(support[order][ok.max()]) if ok.numel() else float(support.max()) + 1e-6
        else:
            self.threshold = float(support.quantile(1 - target_coverage))
        return self

    def predict(self, preds, ctx_err=None):
        pred, _, support = self._run(preds, ctx_err)
        if getattr(self, "method", "") == "ltt" and not self.ltt_info.get("certificate", False):
            # without a certified threshold, abstention is a STATE, not an approximate threshold: everything
            # is rejected, including a future support larger than any seen in calibration
            return pred, torch.zeros_like(support, dtype=torch.bool), support
        return pred, support >= self.threshold, support


def binom_pvalue(n_fail: int, n: int, risk: float) -> float:
    """Exact p-value of H0: failure rate > risk, observing n_fail failures in n accepted cases.
    p = P(Binomial(n, risk) ≤ n_fail). With n = 0 there is no evidence (p = 1)."""
    if n == 0:
        return 1.0
    from scipy.stats import binom
    return float(binom.cdf(n_fail, n, risk))


def ltt_grid(reference_support: torch.Tensor, n_calib: int, risk: float, delta: float, points: int = 15,
             reference_fail: torch.Tensor | None = None, margin: float = 0.8):
    """Decreasing threshold grid for the fixed sequence, computed with data SEPARATE from the calibration
    (v0.9.3). The fixed-sequence test requires the order of the hypotheses to be fixed before seeing the
    data they are tested on; ordering by the supports of the calibration itself does not satisfy this.
    The first threshold is the quantile of the reference support at which ~1.5 m_min accepted cases are
    expected in the calibration (with fewer, not even 0 failures give p ≤ δ). Empty list = nothing certifiable."""
    import math
    m_min = max(1, math.ceil(math.log(delta) / math.log(1 - risk)))
    frac = min(1.0, 1.5 * m_min / max(n_calib, 1))
    if n_calib < m_min:
        return []
    ref = reference_support.double()
    if reference_fail is not None and ref.numel() >= 10:
        # v0.9.6: grid informed by the REFERENCE data (separate from the calibration, so it remains
        # valid). The blind grid started at a very strict threshold, with ~1.5 m_min cases: a
        # single early failure stopped the sequence and nothing was certified (on blood it certified with
        # risk 0.2 and not with 0.3). Now the reference is searched for the widest coverage c* whose estimated
        # selective risk leaves a margin (≤ 0.8 risk) and a few thresholds are tested, from c*/2 to c*: each
        # test has many more cases and, therefore, power.
        f = reference_fail.bool()
        order = ref.argsort(descending=True)
        risk_cum = f[order].double().cumsum(0) / torch.arange(1, ref.numel() + 1)
        cov = torch.arange(1, ref.numel() + 1) / ref.numel()
        ok = (risk_cum <= margin * risk) & (cov >= frac)
        if bool(ok.any()):
            c_star = float(cov[ok].max())
            qs = [1.0 - c for c in (max(frac, c_star / 2), max(frac, 0.75 * c_star), c_star)]
            return sorted({float(torch.quantile(ref, float(min(max(q, 0.0), 1.0)))) for q in qs}, reverse=True)
        # v0.9.7: if the reference suggests no threshold (margin is a heuristic), it does NOT abstain
        # outright: the blind grid is used, which can still certify with the calibration data
    qs = torch.linspace(1.0 - frac, 0.0, points)
    return sorted({float(torch.quantile(ref, float(q))) for q in qs}, reverse=True)


def ltt_threshold(support: torch.Tensor, fail: torch.Tensor, risk: float = 0.1, delta: float = 0.1, grid=None):
    """Learn-then-Test with a fixed-sequence test over decreasing support thresholds.

    The thresholds are scanned from the strictest to the most permissive; each threshold is accepted while its
    p-value is ≤ δ and the scan stops at the first failure (family-wise error control without Bonferroni
    correction, because the order is fixed before seeing the data). Returns the most permissive
    certified threshold and a summary. If none is certified, the threshold stays above every observed
    support: the colony always abstains (the right thing if there is not enough evidence).
    """
    s, f = support.double(), fail.bool()
    if grid is None:
        raise ValueError("ltt_threshold requires a grid fixed with data separate from the calibration "
                         "(ltt_grid). The threshold ordered with the calibration itself is heuristic_threshold, with no guarantee.")
    if True:
        # fixed sequence over a predefined grid: each threshold is accepted while p ≤ δ
        best = float("inf")
        info = {"calibration_accepted": 0, "calibration_coverage": 0.0, "calibration_failure_rate": float("nan"),
                "n_calibration": int(s.numel()), "grid": len(grid), "certificate": False}
        for lam in grid:
            acc = s >= lam
            m, k = int(acc.sum()), int((f & acc).sum())
            if binom_pvalue(k, m, risk) > delta:
                break
            best = float(lam)
            info.update(calibration_accepted=m, calibration_coverage=m / max(s.numel(), 1),
                        calibration_failure_rate=k / max(m, 1), certificate=True)
        return best, info


def heuristic_threshold(support: torch.Tensor, fail: torch.Tensor, risk: float = 0.1, delta: float = 0.1):
    """HEURISTIC threshold, WITH NO STATISTICAL GUARANTEE (it was the grid=None branch of ltt_threshold up to v0.9.3).
    It orders the thresholds with the supports of the calibration itself, which invalidates the fixed-sequence
    test. Kept only for comparison; do not use it to claim risk control."""
    s, f = support.double(), fail.bool()
    order = s.argsort(descending=True)
    s_sorted, f_sorted = s[order], f[order]
    best = float(s.max()) + 1e-6
    certified, cov, rate = 0, 0.0, float("nan")
    cum_fail = f_sorted.long().cumsum(0)
    n_total = s.numel()
    # with fewer than m_min accepted, not even 0 failures give p ≤ δ: those hypotheses cannot be rejected,
    # so the sequence starts at m_min (if it started at 1, it would always stop at the first step)
    import math
    m_min = max(1, math.ceil(math.log(delta) / math.log(1 - risk)))
    for m in range(m_min, n_total + 1):
        if m < n_total and s_sorted[m] == s_sorted[m - 1]:
            continue                                                  # thresholds only between distinct values
        p = binom_pvalue(int(cum_fail[m - 1]), m, risk)
        if p > delta:
            break
        best, certified = float(s_sorted[m - 1]), m
        cov, rate = m / n_total, float(cum_fail[m - 1]) / m
    return best, {"calibration_accepted": certified, "calibration_coverage": cov,
                  "calibration_failure_rate": rate, "n_calibration": n_total, "certificate": False,
                  "heuristic": True}
