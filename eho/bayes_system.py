"""The Bayesian memory as a complete system (v0.10.4): prediction, certificate and sentinel.

Up to v0.10.3 the Bayesian memory was a separate predictor: no certified abstention, no sentinel
and, inside `Twin`, scalars only. Here it gets the two pieces that make it usable:

1. CERTIFICATE (Learn-then-Test, the same procedure as the colony; eho/colony.py). The confidence
   signal is the predictive uncertainty of the posterior itself,
        support(x*) = - mean_D  sd(x*)_d / t_d,         sd² = J* Σ_k J*ᵀ + R   (in units of the tolerance t)
   and, with signal="bayes+ensemble", also the disagreement between agents on the base prediction
   (with "+context", additionally inflated by the context surprise; see inflate_by_context):
        sd² = J* Σ_k J*ᵀ + R + Var_agents[μ_a(x*)].
   Guarantee (with probability ≥ 1 - δ over the calibration):
        P( mean_D |ŷ - y| / t > tolerance  |  accepted ) ≤ risk,
   for the calibrated protocol: k random context measurements from the same patient and one query per
   patient. One certificate per k. As in the colony, the threshold grid comes from a reference
   SEPARATE from the calibration (the validation set).

2. SENTINEL. Standardized surprise with the posterior predictive (the model's EXPECTED uncertainty,
   which already includes what the context taught about the patient):
        z_i = mean_D (y_i - ŷ_i)² / var_i,
   averaged over the patient's measurements that were not used as context. Conformal p-value per patient
   against calibration patients: P(alarm | known patient) ≤ α under exchangeability.

Both are bound to the SHA-256 fingerprint of the agents AND the memory: if either changes, they refuse
to decide. Neither depends on the architecture of the base predictor.
"""
from __future__ import annotations

import torch

from .domains.base import subset
from .bayes_memory import BayesianFieldMemory
from .colony import ltt_grid, ltt_threshold
from ._compat import SpanishAliases, translate_json

SIGNALS = ("bayes", "bayes+ensemble", "bayes+context", "bayes+ensemble+context")


def inflate_by_context(std, z):
    """"+context" signal (v0.10.4): Birge ratio. If the memory describes the patient well, the mean
    surprise z of their context measurements (residual² / predictive variance, leave-one-out) is ≈ 1; if
    it is larger, the predicted uncertainty is optimistic FOR THIS PATIENT and the variance is inflated by
    max(1, z). No parameters to estimate: it does not affect the certificate's validity. z = NaN (no context): unchanged."""
    if z is None or z != z:
        return std
    return std * max(1.0, float(z)) ** 0.5


def system_fingerprint(agents, mb, protocol=None) -> str:
    from .sentinel import agents_fingerprint
    return agents_fingerprint(list(agents) + [mb], protocol)


# ------------------------------------------------------------------------------------------- features
@torch.no_grad()
def features(mb, agents, ds, chunk: int = 256):
    """Everything the memory needs from a dataset, in a single pass per agent:
    mu [B, D] (mean of the agents), disp [B, D] (variance between agents), J [B, D, r] and, if the memory
    is a field memory, muf [B, N, F] and Jf [B, N, F, r]."""
    fields = isinstance(mb, BayesianFieldMemory)
    out = {k: [] for k in ("mu", "disp", "J", "muf", "Jf")}
    B = ds["episode"].numel()
    for i in range(0, B, chunk):
        part = subset(ds, torch.arange(i, min(i + chunk, B)))
        P, F, PF, T = [], [], [], []
        for a in agents:
            a.eval()
            o, rep = a(part), a.representations(part)
            P.append(o["scalars"].cpu()); F.append(rep["pooled"].cpu())
            if fields:
                PF.append(o["fields"].cpu()); T.append(rep["tokens"].cpu())
        P = torch.stack(P)
        out["mu"].append(P.mean(0))
        out["disp"].append(P.var(0, unbiased=False))
        out["J"].append(mb.J(torch.cat(F, -1)))
        if fields:
            out["muf"].append(torch.stack(PF).mean(0)); out["Jf"].append(mb.Jf(torch.cat(T, -1)))
    return {k: torch.cat(v) for k, v in out.items() if v}


@torch.no_grad()
def posterior_de(mb, R, y, ctx, yf=None, use_fields: bool = True):
    """Posterior (m, Σ) with the measurements at indices ctx (from a single patient)."""
    ec = (y[ctx].float() - R["mu"][ctx]) / mb.y_scale
    if isinstance(mb, BayesianFieldMemory):
        if use_fields and yf is not None and "Jf" in R:
            efc = (yf[ctx].float() - R["muf"][ctx]) / mb.f_scale
            return mb.posterior_fields(R["J"][ctx], ec, R["Jf"][ctx], efc)
        return mb.posterior_fields(R["J"][ctx], ec)
    return mb.posterior(R["J"][ctx], ec)


@torch.no_grad()
def predictive_from(mb, R, q, m, S, signal: str = "bayes"):
    """Mean and SD (physical units) of the scalars at indices q; with fields if present."""
    mean, var = mb.predictive(R["J"][q], m, S)
    var = var * mb.y_scale ** 2
    if signal not in SIGNALS:
        raise ValueError(f"unknown signal: {signal} (use {SIGNALS})")
    if "ensemble" in signal:
        var = var + R["disp"][q]
    out = {"scalars": R["mu"][q] + mean * mb.y_scale, "std": var.sqrt(), "base": R["mu"][q],
           "agent_spread": R["disp"][q].sqrt()}
    if "Jf" in R:
        mf, vf = mb.predictive_fields(R["Jf"][q], m, S)
        out.update(fields=R["muf"][q] + mf * mb.f_scale, fields_std=vf.sqrt() * mb.f_scale,
                   base_fields=R["muf"][q])
    return out


def _split(ds, k: int, seed: int, n_queries: int | None = 1):
    """Per patient: k random context measurements and n_queries of the remaining ones (None = all).
    Patients with fewer than k + 1 measurements are skipped. Returns a list of (ctx, queries)."""
    g = torch.Generator().manual_seed(seed)
    parts = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        if ids.numel() < k + 1:
            continue
        ids = ids[torch.randperm(ids.numel(), generator=g)]
        rest = ids[k:] if n_queries is None else ids[k:k + n_queries]
        parts.append((ids[:k], rest))
    return parts


# ------------------------------------------------------------------------------------- context sentinel
@torch.no_grad()
def context_surprise(mb, R, y, ctx, yf=None, use_fields: bool = True) -> float:
    """Surprise of the k context measurements among themselves, leave-one-out (order-independent):
    each measurement i is predicted with the posterior of the others and z_i = mean (residual² / predictive
    variance), of scalars and, if the memory is a field memory, also of fields. Returns the mean of z_i
    (NaN if k = 0). Uses only what is available at prediction time: the context."""
    k = int(ctx.numel())
    if k == 0:
        return float("nan")
    fields = use_fields and yf is not None and "Jf" in R
    zs = []
    for i in range(k):
        rest, one = torch.cat([ctx[:i], ctx[i + 1:]]), ctx[i:i + 1]
        m, S = posterior_de(mb, R, y, rest, yf, use_fields)
        mean, var = mb.predictive(R["J"][one], m, S)
        res = (y[one].float() - R["mu"][one]) / mb.y_scale - mean
        z = (res ** 2 / var).mean()
        if fields:
            mf, vf = mb.predictive_fields(R["Jf"][one], m, S)
            rf = (yf[one].float() - R["muf"][one]) / mb.f_scale - mf
            z = 0.5 * (z + (rf ** 2 / vf).mean())
        zs.append(float(z))
    return sum(zs) / k


class ContextSentinel(SpanishAliases):
    """Sentinel that decides with the SAME k measurements used for prediction (v0.10.4, composite
    rule). Conformal p-value of context_surprise against calibration patients with the same k:
    P(p ≤ α | known patient) ≤ α. Without context (k = 0) there is no evidence and it is not used."""

    def __init__(self, k: int, alpha: float = 0.1, use_fields: bool = True):
        if k < 1:
            raise ValueError("the context sentinel needs at least one measurement (k ≥ 1)")
        self.k, self.alpha, self.use_fields = int(k), alpha, use_fields
        self.cal, self.fingerprint = None, None

    def fit(self, mb, agents, calib, seed: int = 0):
        R = features(mb, agents, calib)
        z = [context_surprise(mb, R, calib["scalars"], ctx, calib.get("fields"), self.use_fields)
             for ctx, _ in _split(calib, self.k, seed)]
        z = torch.tensor(z, dtype=torch.float64)
        # v0.12.3: a non-finite calibration score is dropped (as BayesSentinel does); kept, it sorted last and made
        # every later p-value too small. At deployment a NaN score still counts as an alarm.
        self.n_dropped = int((~torch.isfinite(z)).sum())
        self.cal = z[torch.isfinite(z)].sort().values
        if self.cal.numel() < 1.0 / self.alpha - 1:
            raise ValueError(f"context sentinel: {self.cal.numel()} patients are not enough for α = {self.alpha}")
        self.fingerprint = system_fingerprint(agents, mb, self.description())
        return self

    def description(self):
        return {"k": self.k, "alpha": self.alpha, "use_fields": self.use_fields, "kind": "context"}

    def legacy_description(self):
        """The description as written up to v0.10.4 (Spanish keys): verifies fingerprints of old files."""
        return {"k": self.k, "alpha": self.alpha, "usar_campos": self.use_fields, "tipo": "contexto"}

    def pvalue(self, z: float) -> float:
        if z != z:
            return float("nan")
        n = self.cal.numel()
        ge = n - int(torch.searchsorted(self.cal, torch.tensor([float(z)]), right=False))
        return (ge + 1.0) / (n + 1.0)

    def current(self, agents, mb) -> bool:
        return self.fingerprint is not None and self.fingerprint == system_fingerprint(agents, mb, self.description())

    def to_state(self):
        import json
        return {"desc_json": json.dumps(self.description()), "cal": self.cal.clone(), "fingerprint": self.fingerprint or ""}

    @classmethod
    def from_state(cls, e):
        import json
        d = translate_json(e["desc_json"])
        c = cls(d["k"], d["alpha"], d["use_fields"])
        c.cal, c.fingerprint = e["cal"], e["fingerprint"] or None
        return c


# ------------------------------------------------------------------------------------------ certificate
ALARM_SUPPORT = -1e9          # support of a query whose patient triggered the sentinel: no threshold in the
                             # grid admits it (they are bounded at ALARM_SUPPORT / 2)


class BayesCertificate(SpanishAliases):
    """Certified abstention (LTT) for the Bayesian memory prediction with k measurements."""

    def __init__(self, k: int, risk: float = 0.1, delta: float = 0.1, tolerance: float = 1.0,
                 fail_scale=None, signal: str = "bayes", use_fields: bool = True, sentinel=None,
                 failure="mean"):
        """failure (v0.12.2): the event the certificate controls, with e_j = |ŷ_j − y_j| / t_j:
          "mean"  mean_j e_j > tolerance (preregistered; an error in one output can be offset by another)
          "max"   max_j e_j > tolerance (every output must be within its tolerance)
          int j   e_j > tolerance (only output j, e.g. 0 = 2-h glucose)
        The support signal is aggregated over the outputs in the same way.
        sentinel (v0.10.4): a ContextSentinel with the same k, already calibrated on OTHER patients. If
        given, the rule is COMPOSITE: accept only if the sentinel does not alarm and the support exceeds the
        threshold, and the threshold is certified with that same rule, so the LTT guarantee holds for the
        composite decision."""
        if signal not in SIGNALS:
            raise ValueError(f"unknown signal: {signal} (use {SIGNALS})")
        self.k, self.risk, self.delta, self.tolerance, self.signal = int(k), risk, delta, tolerance, signal
        self.use_fields, self.sentinel = use_fields, sentinel
        if not (failure in ("mean", "max") or (isinstance(failure, int) and not isinstance(failure, bool))):
            raise ValueError(f"failure must be 'mean', 'max' or an output index, not {failure!r}")
        if isinstance(failure, int) and not isinstance(failure, bool) and failure < 0:
            raise ValueError("failure: an output index must be ≥ 0")
        self.failure = failure
        if sentinel is not None and sentinel.k != self.k:
            raise ValueError("the context sentinel must have the same k as the certificate")
        self.fail_scale = torch.as_tensor(fail_scale, dtype=torch.float32)
        self.threshold, self.info, self.fingerprint = float("inf"), {"certificate": False}, None

    def support(self, std, p_sentinel=None):
        a = -self._aggregate(std / self.fail_scale)
        # v0.12.2: a non-finite uncertainty never passes a threshold (before, NaN support was compared as-is)
        a = torch.where(torch.isfinite(a), a, torch.full_like(a, ALARM_SUPPORT))
        if self.sentinel is not None:
            # v0.12.2: fail-safe. With the composite rule, a missing or NaN sentinel p-value counts as an alarm
            # (before, it counted as "no alarm" and the prediction could be accepted)
            alarm = p_sentinel is None or p_sentinel != p_sentinel or p_sentinel <= self.sentinel.alpha
            if alarm:
                a = torch.full_like(a, ALARM_SUPPORT)
        return a

    def needs_fields(self, mb) -> bool:
        """v0.12.2: True if the certificate was calibrated with measured fields in the context (older
        certificates without the flag: assumed so whenever fields were enabled on a field memory)."""
        return bool(self.info.get("fields_used", self.use_fields and isinstance(mb, BayesianFieldMemory)))

    def p_sentinel(self, mb, R, y, ctx, yf=None):
        if self.sentinel is None:
            return None
        return self.sentinel.pvalue(context_surprise(mb, R, y, ctx, yf, self.sentinel.use_fields))

    def fails(self, pred, y):
        """v0.12.2: a prediction or a true value that is not finite counts as a failure (before, NaN > tolerance
        was False and a missing value counted as a success in the calibration)."""
        err = self._aggregate((pred - y).abs() / self.fail_scale)
        return (err > self.tolerance) | ~torch.isfinite(err)

    def _aggregate(self, e):
        """[..., D] -> [...] according to the failure event (a NaN in any output stays NaN)."""
        f = getattr(self, "failure", "mean")
        if f == "mean":
            return e.mean(-1)
        if f == "max":
            return torch.where(torch.isnan(e).any(-1), torch.full_like(e[..., 0], float("nan")), e.max(-1).values)
        return e[..., int(f)]

    @torch.no_grad()
    def _protocol(self, mb, agents, ds, seed):
        R = features(mb, agents, ds)
        A, Fa = [], []
        for ctx, q in _split(ds, self.k, seed):
            m, S = posterior_de(mb, R, ds["scalars"], ctx, ds.get("fields"), self.use_fields)
            p = predictive_from(mb, R, q, m, S, self.signal)
            if "context" in self.signal:
                z = context_surprise(mb, R, ds["scalars"], ctx, ds.get("fields"), self.use_fields)
                p["std"] = inflate_by_context(p["std"], z)
            pc = self.p_sentinel(mb, R, ds["scalars"], ctx, ds.get("fields"))
            A.append(self.support(p["std"], pc)); Fa.append(self.fails(p["scalars"], ds["scalars"][q].float()))
        if not A:
            raise ValueError(f"no patient has k + 1 = {self.k + 1} measurements")
        return torch.cat(A), torch.cat(Fa)

    def fit(self, mb, agents, reference, calib, seed: int = 0):
        """reference: sets the threshold grid (separate from the calibration). calib: other patients."""
        from .domains import assert_disjoint
        assert_disjoint(reference, calib, "reference and calibration of the Bayesian certificate")
        if self.sentinel is not None and not self.sentinel.current(agents, mb):
            raise RuntimeError("the context sentinel is not calibrated with these agents and this memory")
        a0, f0 = self._protocol(mb, agents, reference, seed)
        a, f = self._protocol(mb, agents, calib, seed + 1)
        grid = ltt_grid(a0, a.numel(), self.risk, self.delta, reference_fail=f0)
        # composite rule: no threshold may admit a patient with an alarm. v0.12.2: applied always, because a
        # non-finite uncertainty is also mapped to ALARM_SUPPORT and a reference patient with one could put
        # -1e9 into the grid. It is a fixed transformation of the grid (decided before seeing the
        # calibration), so the sequence remains valid; with finite supports it changes nothing
        grid = sorted({max(float(x), ALARM_SUPPORT / 2) for x in grid}, reverse=True)
        self.threshold, self.info = ltt_threshold(a, f, self.risk, self.delta, grid=grid)
        self.info["failure_rate_without_abstention"] = float(f.float().mean())
        # v0.12.2: the protocol the guarantee covers includes whether measured fields informed the posterior
        self.info["fields_used"] = bool(self.use_fields and isinstance(mb, BayesianFieldMemory)
                                        and calib.get("fields") is not None and calib["fields"].numel() > 0)
        self.info["observation"] = getattr(mb, "observation", "independent")
        self.fingerprint = system_fingerprint(agents, mb, self.description())
        return self

    def description(self):
        return {"k": self.k, "risk": self.risk, "delta": self.delta, "tolerance": self.tolerance,
                "signal": self.signal, "use_fields": self.use_fields,
                "fail_scale": [round(float(x), 8) for x in self.fail_scale.flatten()],
                "sentinel": self.sentinel.description() if self.sentinel is not None else None,
                "fingerprint_sentinel": self.sentinel.fingerprint if self.sentinel is not None else None,
                "context_selection": "k random measurements from the patient", "unit": "one query per patient",
                **({"failure": self.failure} if getattr(self, "failure", "mean") != "mean" else {})}
                # (unchanged for the preregistered "mean": older fingerprints stay valid)

    def legacy_description(self):
        """The description as written up to v0.10.4 (Spanish keys and values): verifies old fingerprints."""
        sig = "+".join({"ensemble": "ensamble", "context": "contexto"}.get(x, x) for x in self.signal.split("+"))
        return {"k": self.k, "riesgo": self.risk, "delta": self.delta, "tolerancia": self.tolerance,
                "senal": sig, "usar_campos": self.use_fields,
                "escala_falla": [round(float(x), 8) for x in self.fail_scale.flatten()],
                "centinela": self.sentinel.legacy_description() if self.sentinel is not None else None,
                "centinela_huella": self.sentinel.fingerprint if self.sentinel is not None else None,
                "seleccion_contexto": "k mediciones al azar del paciente", "unidad": "una consulta por paciente"}

    def accept(self, std, agents, mb, p_sentinel=None, pred=None):
        """Bool per query. False if there is no certificate or if agents or memory changed. With the composite
        rule, p_sentinel is the context sentinel's p-value for this patient. pred (v0.12.2): the predicted
        scalars; a query whose prediction is not finite is never accepted."""
        # v0.12.3: compared in double, as in calibration (colony.ltt_threshold), so a support equal to the
        # threshold after float32 rounding is decided the same way in both
        ok = (self.support(std, p_sentinel).double() >= self.threshold) & torch.isfinite(std).all(-1)
        if pred is not None:
            ok = ok & torch.isfinite(pred).all(-1)
        current = self.info.get("certificate", False) and self.fingerprint == system_fingerprint(agents, mb, self.description())
        return ok if current else torch.zeros_like(ok)

    # persistence without pickle
    def to_state(self):
        import json
        return {"desc_json": json.dumps(self.description()), "threshold": float(self.threshold),
                "info_json": json.dumps(self.info), "fingerprint": self.fingerprint or "",
                "fail_scale": self.fail_scale.clone(),
                "sentinel": self.sentinel.to_state() if self.sentinel is not None else {}}

    @classmethod
    def from_state(cls, e):
        import json
        d = translate_json(e["desc_json"])
        cen = ContextSentinel.from_state(e["sentinel"]) if e.get("sentinel") else None
        c = cls(d["k"], d["risk"], d["delta"], d["tolerance"], e["fail_scale"], d["signal"], d["use_fields"], cen,
                d.get("failure", "mean"))
        c.threshold, c.info, c.fingerprint = float(e["threshold"]), translate_json(e["info_json"]), e["fingerprint"] or None
        return c


# ---------------------------------------------------------------------------------------------- sentinel
SENTINEL_SCORES = ("scalars", "fields", "scalars+fields", "latent", "all")


class BayesSentinel(SpanishAliases):
    """Is this patient compatible with what is known? Conformal p-value of the mean standardized
    surprise of their measurements, with k of them as context (k = 0: base prediction only).

    score (v0.12.1): what the surprise is computed on, for the measurements outside the context.
      "scalars"         the global outputs only (as up to v0.12.0);
      "fields"          the measured fields (e.g. the CGM curve), per token, under the field predictive;
      "scalars+fields"  the mean of the two;
      "latent"          how unusual the patient's inferred state is: m' (I - Σ)^-1 m / r, where (m, Σ) is the
                        posterior from the k context measurements. Under the prior z ~ N(0, I) the posterior mean has
                        covariance I - Σ, so this is a χ²_r / r (exactly for the scalar memory; with fields the posterior is tempered, τ < 1, and
                        it is only approximately so; the conformal p-value does not rely on it). It sees a shift that the memory ABSORBS by adapting
                        to the patient (small residuals, but an atypical z);
      "all"             two tests in one: the residuals (scalars, plus fields if any) and latent, each with its own
                        conformal p-value, combined with Bonferroni (p = min(1, 2 min_j p_j)), so the false-alarm
                        rate stays at most α. Their raw scores are on different scales and are not averaged.
    A shift that changes the SHAPE of the response (e.g. a late glucose peak that does not come back) can leave
    the scalars almost unchanged and show only in the fields. The conformal guarantee holds for any score: the
    tokens of a curve are correlated, which only changes the power, not the false-alarm rate."""

    def __init__(self, k: int = 2, alpha: float = 0.05, use_fields: bool = True, score: str = "scalars"):
        if score not in SENTINEL_SCORES:
            raise ValueError(f"unknown sentinel score: {score} (use {SENTINEL_SCORES})")
        self.k, self.alpha, self.use_fields, self.score = int(k), alpha, use_fields, score
        self.cal_ep, self.fingerprint = None, None

    @torch.no_grad()
    def scores(self, mb, agents, ds, seed: int = 0):
        """Surprise per patient (NaN if there are no measurements outside the context) and their episodes.
        [n] for every score except "all", which gives [n, 2] (residuals, latent)."""
        R = features(mb, agents, ds)
        eps = ds["episode"].unique()
        z = torch.full((eps.numel(), 2) if self.score == "all" else (eps.numel(),), float("nan"))
        parts = {int(ds["episode"][c[0] if c.numel() else q[0]]): (c, q) for c, q in _split(ds, self.k, seed, None)}
        for i, e in enumerate(eps.tolist()):
            if e not in parts:
                continue
            ctx, q = parts[e]
            m, S = posterior_de(mb, R, ds["scalars"], ctx, ds.get("fields"), self.use_fields)
            parts_z, lat = [], None
            if self.score in ("scalars", "scalars+fields", "all"):
                mean, var = mb.predictive(R["J"][q], m, S)
                res = (ds["scalars"][q].float() - R["mu"][q]) / mb.y_scale - mean
                parts_z.append((res ** 2 / var).mean())
            if self.score in ("fields", "scalars+fields") or (self.score == "all" and "Jf" in R):
                mf, vf = mb.predictive_fields(R["Jf"][q], m, S)
                rf = (ds["fields"][q].float() - R["muf"][q]) / mb.f_scale - mf
                parts_z.append((rf ** 2 / vf.clamp(min=1e-12)).mean())
            if self.score in ("latent", "all"):
                C = torch.eye(m.numel(), dtype=S.dtype) - S                     # covariance of m under the prior
                ev, U = torch.linalg.eigh(0.5 * (C + C.T))
                keep = ev > 1e-6                                              # directions the context informs
                proj = U[:, keep].T @ m
                lat = (proj ** 2 / ev[keep]).sum() / max(int(keep.sum()), 1)
                if self.score == "latent":
                    parts_z.append(lat)
            if self.score == "all":
                z[i, 0], z[i, 1] = torch.stack(parts_z).mean(), lat
            else:
                z[i] = torch.stack(parts_z).mean()
        return z, eps

    def fit(self, mb, agents, calib, seed: int = 0):
        if self.score in ("fields", "scalars+fields") and not (isinstance(mb, BayesianFieldMemory) and calib.get("fields") is not None):
            raise ValueError(f"sentinel score '{self.score}' needs a field memory and measured fields")
        if self.score in ("latent", "all") and self.k < 1:
            raise ValueError(f"sentinel score '{self.score}' needs k >= 1 context measurements")
        z, _ = self.scores(mb, agents, calib, seed)
        ok = ~torch.isnan(z) if z.dim() == 1 else ~torch.isnan(z).any(-1)
        self.cal_ep = z[ok].sort(dim=0).values                      # [n] or [n, 2], each column sorted
        need = 1.0 / self.alpha - 1 if z.dim() == 1 else 2.0 / self.alpha - 1   # Bonferroni needs twice as many
        if self.cal_ep.shape[0] < need:
            raise ValueError(f"sentinel: {self.cal_ep.shape[0]} calibration patients are not enough for α = {self.alpha}")
        self.fingerprint = system_fingerprint(agents, mb, self.description())
        return self

    def description(self):
        d = {"k": self.k, "alpha": self.alpha, "use_fields": self.use_fields}
        if self.score != "scalars":                  # unchanged for the default: older fingerprints stay valid
            d["score"] = self.score
        return d

    def legacy_description(self):
        return {"k": self.k, "alpha": self.alpha, "usar_campos": self.use_fields}

    def pvalues(self, mb, agents, ds, seed: int = 0):
        if self.fingerprint is None or self.fingerprint != system_fingerprint(agents, mb, self.description()):
            raise RuntimeError("Bayesian sentinel: agents or memory changed since calibration; recalibrate")
        z, eps = self.scores(mb, agents, ds, seed)

        def conformal(cal, x):
            n = cal.numel()
            ge = n - torch.searchsorted(cal.contiguous(), torch.nan_to_num(x, nan=0.0).contiguous(), right=False)
            return (ge.float() + 1.0) / (n + 1.0)
        if z.dim() == 1:
            p, bad = conformal(self.cal_ep, z), torch.isnan(z)
        else:                                                         # "all": Bonferroni over the two tests
            pj = torch.stack([conformal(self.cal_ep[:, j], z[:, j]) for j in range(z.shape[1])], -1)
            p, bad = (z.shape[1] * pj.min(-1).values).clamp(max=1.0), torch.isnan(z).any(-1)
        return torch.where(bad, torch.full_like(p, float("nan")), p), eps

    def states(self, mb, agents, ds, seed: int = 0):
        p, eps = self.pvalues(mb, agents, ds, seed)
        return ["insufficient_evidence" if x != x else ("out_of_distribution" if x <= self.alpha else "compatible")
                for x in p.tolist()], p, eps

    def to_state(self):
        import json
        return {"desc_json": json.dumps(self.description()), "cal_ep": self.cal_ep.clone(), "fingerprint": self.fingerprint or ""}

    @classmethod
    def from_state(cls, e):
        import json
        d = translate_json(e["desc_json"])
        c = cls(d["k"], d["alpha"], d["use_fields"], d.get("score", "scalars"))
        c.cal_ep, c.fingerprint = e["cal_ep"], e["fingerprint"] or None
        return c


def rebind_legacy_fingerprints(agents, mb, certificates, sentinel=None) -> int:
    """v0.11: certificates and sentinels saved up to v0.10.4 were fingerprinted with the Spanish protocol
    description. If a stored fingerprint matches the OLD description for these exact agents and memory
    (same integrity check as before), bind it to the new description. Anything else stays invalid."""
    n = 0
    for c in list(certificates) + ([sentinel] if sentinel is not None else []):
        if c is None or c.fingerprint is None:
            continue
        old = system_fingerprint(agents, mb, c.legacy_description())   # uses the sentinel's old fingerprint
        cen = getattr(c, "sentinel", None)
        if cen is not None and cen.fingerprint == system_fingerprint(agents, mb, cen.legacy_description()):
            cen.fingerprint = system_fingerprint(agents, mb, cen.description())
            n += 1
        if c.fingerprint == old:
            c.fingerprint = system_fingerprint(agents, mb, c.description())
            n += 1
    return n
