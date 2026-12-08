"""Low-rank Bayesian memory (v0.10): what the memory KNOWS about a patient, with its uncertainty.

Model. For a patient p with latent state z_p ∈ R^r (what is not seen: hidden cellular parameters),

        y(x) = μ(x) + J(x) z_p + ε,        z_p ~ N(0, I),   ε ~ N(0, R),

where μ(x) is the ensemble prediction without measurements from the patient, J(x) ∈ R^{D×r} a learned
sensitivity matrix (a function of the agents' frozen features) and R = diag(σ²) the noise.
Everything is expressed in units of the residual scale, so the prior N(0, I) loses no generality.

With k measurements {(x_i, y_i)} and residuals e_i = y_i - μ(x_i), the posterior is Gaussian and closed-form:

        Σ_k = ( I + Σ_i J_iᵀ R⁻¹ J_i )⁻¹,        m_k = Σ_k Σ_i J_iᵀ R⁻¹ e_i,
        ŷ(x*) = μ(x*) + J* m_k,                  Cov[y(x*)] = J* Σ_k J*ᵀ + R.

Properties that are tested (tests/test_v0100.py):
  1. Σ_k ⪯ Σ_{k-1}: no measurement increases the posterior uncertainty (within the model).
  2. The Kalman-style recursive update matches the batch formula and does not depend on the order.
  3. Without measurements the base prediction is recovered: no retraining and no gradient steps.

Measurement design (what to measure on a patient):
  - D-optimal: information gain about z,  EIG(x) = ½ log det( I + Σ^{1/2} J_xᵀ R⁻¹ J_x Σ^{1/2} ).
  - Targeted at an objective G (e.g. the prediction at the conditions of interest x*), with g = J*:
        Δ_G(x) = tr[ J* Σ J_xᵀ (J_x Σ J_xᵀ + R)⁻¹ J_x Σ J*ᵀ ]      (variance reduction of G)
    and acquisition  a(x) = Δ_G(x) / C(x)^λ,  with C the cost of the measurement.

Limits, stated up front: it is a linear-Gaussian model on learned features. Σ measures the uncertainty
WITHIN the model; if the model is misspecified, measuring more does not guarantee less error. The
coordinates of z are not rigidity or aggregation: they have no physical meaning without supervision that
identifies them.
"""
import math

import torch
import torch.nn as nn

from .domains.base import subset
from ._compat import SpanishAliases


class BayesianMemory(SpanishAliases, nn.Module):
    def __init__(self, d_feat: int, n_out: int, r: int = 4, hidden: int = 64):
        super().__init__()
        self.r, self.n_out = r, n_out
        self.jnet = nn.Sequential(nn.Linear(d_feat, hidden), nn.GELU(), nn.Linear(hidden, n_out * r))
        self.log_sigma = nn.Parameter(torch.zeros(n_out))            # noise per output, in scaled units
        self.register_buffer("f_mu", torch.zeros(d_feat))
        self.register_buffer("f_sd", torch.ones(d_feat))
        self.register_buffer("y_scale", torch.ones(n_out))

    # ------------------------------------------------------------------ model pieces
    def J(self, feats):
        return self.jnet((feats - self.f_mu) / self.f_sd).view(-1, self.n_out, self.r)

    @property
    def R(self):
        return torch.exp(2 * self.log_sigma).clamp(min=1e-6)        # variances [D]

    def posterior(self, Jc, ec):
        """Jc [k, D, r], ec [k, D] (scaled residuals). Returns m [r], Σ [r, r]."""
        I = torch.eye(self.r, dtype=Jc.dtype, device=Jc.device)
        if Jc.shape[0] == 0:
            return torch.zeros(self.r, dtype=Jc.dtype, device=Jc.device), I
        Ri = 1.0 / self.R.to(Jc.dtype)
        A = I + torch.einsum("kdr,d,kds->rs", Jc, Ri, Jc)
        Sigma = torch.linalg.inv(A)
        m = Sigma @ torch.einsum("kdr,d,kd->r", Jc, Ri, ec)
        return m, 0.5 * (Sigma + Sigma.T)

    def kalman_update(self, m, Sigma, Jx, ex):
        """One more measurement (Jx [D, r], ex [D]): recursive update, without revisiting the previous data."""
        S = Jx @ Sigma @ Jx.T + torch.diag(self.R.to(Jx.dtype))
        K = Sigma @ Jx.T @ torch.linalg.inv(S)
        m2 = m + K @ (ex - Jx @ m)
        S2 = Sigma - K @ Jx @ Sigma
        return m2, 0.5 * (S2 + S2.T)

    def predictive(self, Jq, m, Sigma):
        """Mean [B, D] and marginal variance [B, D] of the scaled residuals at the queries."""
        mean = torch.einsum("bdr,r->bd", Jq, m)
        var = torch.einsum("bdr,rs,bds->bd", Jq, Sigma, Jq) + self.R.to(Jq.dtype)
        return mean, var

    # ------------------------------------------------------------------ measurement design
    def eig(self, Sigma, Jx):
        """Expected information gain about z from measuring at x (Jx [D, r]) given Σ."""
        eye = torch.eye(self.r, dtype=Sigma.dtype, device=Sigma.device)
        # v0.12.3: jitter relative to the scale of Σ (1e-9 absolute is below float32 resolution) and on its device
        L = torch.linalg.cholesky(0.5 * (Sigma + Sigma.T) + 1e-6 * float(torch.trace(Sigma).abs()) / self.r * eye)
        M = L.T @ Jx.T @ torch.diag(1.0 / self.R.to(device=Jx.device, dtype=Jx.dtype)) @ Jx @ L
        return 0.5 * torch.logdet(eye + M)

    def delta_G(self, Sigma, Jx, Jt):
        """Reduction of the total variance of the target (Jt [T, D, r]) from measuring at x (Jx [D, r])."""
        S = Jx @ Sigma @ Jx.T + torch.diag(self.R.to(Jx.dtype))
        C = torch.einsum("tdr,rs->tds", Jt, Sigma) @ Jx.T                     # [T, D, D]
        return torch.einsum("tde,ef,tdf->", C, torch.linalg.inv(S), C)

    def posterior_after(self, Sigma, Jx):
        """Σ after measuring at x: it does not depend on the measured value (linear-Gaussian model)."""
        S = Jx @ Sigma @ Jx.T + torch.diag(self.R.to(Jx.dtype))
        S2 = Sigma - Sigma @ Jx.T @ torch.linalg.inv(S) @ Jx @ Sigma
        return 0.5 * (S2 + S2.T)


# -------------------------------------------------------------------------------------------- features
@torch.no_grad()
def base_and_features(agents, ds, chunk: int = 256):
    """μ(x): mean of the agents WITHOUT context [B, D]; features: concatenated global states [B, Σ d_a]."""
    mus, feats = [], []
    B = ds["episode"].numel()
    for i in range(0, B, chunk):
        part = subset(ds, torch.arange(i, min(i + chunk, B)))
        P, F = [], []
        for a in agents:
            a.eval()
            P.append(a(part)["scalars"].cpu())
            F.append(a.representations(part)["pooled"].cpu())
        mus.append(torch.stack(P).mean(0))
        feats.append(torch.cat(F, -1))
    return torch.cat(mus), torch.cat(feats)


def fit_bayes_memory(agents, train, r: int = 4, steps: int = 400, lr: float = 3e-3, seed: int = 0,
                      k_max: int = 5, verbose: bool = False) -> BayesianMemory:
    """Fits J and the noise on the training episodes, without touching the agents.
    Loss: Gaussian predictive likelihood of each episode's queries given k random measurements
    from the same episode (k between 1 and k_max): it trains exactly what is used later."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    mu, feats = base_and_features(agents, train)
    y = train["scalars"].float()
    res = y - mu
    mb = BayesianMemory(feats.shape[1], y.shape[1], r)
    mb.f_mu.copy_(feats.mean(0)); mb.f_sd.copy_(feats.std(0).clamp(min=1e-6))
    mb.y_scale.copy_(res.std(0).clamp(min=1e-6))
    e = res / mb.y_scale
    eps = train["episode"].unique()
    idx = {int(ep): torch.nonzero(train["episode"] == ep).flatten() for ep in eps}
    opt = torch.optim.Adam(mb.parameters(), lr=lr)
    for step in range(steps):
        loss, n = 0.0, 0
        for ep in eps[torch.randperm(eps.numel(), generator=g)[:16]].tolist():
            ids = idx[ep][torch.randperm(idx[ep].numel(), generator=g)]
            if ids.numel() < 2:
                continue
            k = int(torch.randint(1, min(k_max, ids.numel() - 1) + 1, (1,), generator=g))
            Jall = mb.J(feats[ids])
            m, S = mb.posterior(Jall[:k], e[ids[:k]])
            mean, var = mb.predictive(Jall[k:], m, S)
            loss = loss + (0.5 * ((e[ids[k:]] - mean) ** 2 / var + var.log())).mean()
            n += 1
        loss = loss / max(n, 1)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and step % 100 == 0:
            print(f"  Bayesian memory, step {step}: NLL {float(loss):.4f}", flush=True)
    return mb.eval()


@torch.no_grad()
def choose_measurements(mb: BayesianMemory, J_pool, J_target=None, n: int = 2, cost=None, lam: float = 1.0,
                        criterion: str = "target", Sigma=None, generator=None):
    """Chooses n measurements from the candidate set, one at a time (greedy), without needing their values.
    criterion: "target" (Δ_G / C^λ; needs J_target), "d_optimal" (EIG / C^λ) or "random".
    Returns the chosen indices and the resulting Σ."""
    Sigma = torch.eye(mb.r, dtype=J_pool.dtype) if Sigma is None else Sigma
    cost = torch.ones(J_pool.shape[0]) if cost is None else torch.as_tensor(cost, dtype=torch.float32)
    free, chosen = list(range(J_pool.shape[0])), []
    for _ in range(min(n, len(free))):
        if criterion == "random":
            j = free[int(torch.randint(len(free), (1,), generator=generator))]
        else:
            if criterion == "target":
                if J_target is None:
                    raise ValueError("the 'target' criterion needs J_target")
                val = [float(mb.delta_G(Sigma, J_pool[i], J_target)) for i in free]
            elif criterion == "d_optimal":
                val = [float(mb.eig(Sigma, J_pool[i])) for i in free]
            else:
                raise ValueError(f"unknown criterion: {criterion}")
            j = free[max(range(len(free)), key=lambda t: val[t] / float(cost[free[t]]) ** lam)]
        chosen.append(j)
        free.remove(j)
        Sigma = mb.posterior_after(Sigma, J_pool[j])
    return chosen, Sigma


# ------------------------------------------------------------------------------- fields (v0.10.3)
class BayesianFieldMemory(BayesianMemory):
    """The same memory, with the FIELDS as observations and as prediction (v0.10.3).

    The patient's latent state is a single one and explains both the scalars and the fields:

        s(x)   = μ_s(x)   + J_s(x) z_p + ε_s,          ε_s ~ N(0, R)
        f(x)_n = μ_f(x)_n + J_f(x)_n z_p + ε_f,        ε_f ~ N(0, σ_f²)      (one term per point n)

    with J_f a function of the predictor's PER-POINT features. The posterior is still closed-form:

        Σ_k = ( I + Σ_i J_sᵀ R⁻¹ J_s + τ Σ_i Σ_n J_fᵀ J_f / σ_f² )⁻¹.

    τ ∈ (0, 1] tempers the likelihood of the fields: residuals at neighboring points are
    correlated and treating them as independent would make the posterior overconfident. τ is learned
    with the predictive likelihood. Since τ > 0, Σ_k ⪯ Σ_{k-1} is preserved.
    It does not depend on the predictor's architecture: only on it exposing `representations`."""

    def __init__(self, d_feat: int, n_out: int, d_tok: int, n_fields: int, r: int = 4, hidden: int = 64):
        super().__init__(d_feat, n_out, r, hidden)
        self.n_fields = n_fields
        self.jnet_f = nn.Sequential(nn.Linear(d_tok, hidden), nn.GELU(), nn.Linear(hidden, n_fields * r))
        self.log_sigma_f = nn.Parameter(torch.zeros(n_fields))
        self.logit_temp = nn.Parameter(torch.tensor(-2.0))
        self.register_buffer("t_mu", torch.zeros(d_tok))
        self.register_buffer("t_sd", torch.ones(d_tok))
        self.register_buffer("f_scale", torch.ones(n_fields))

    def Jf(self, tok):
        """tok [B, N, d_tok] -> [B, N, n_fields, r]."""
        return self.jnet_f((tok - self.t_mu) / self.t_sd).view(*tok.shape[:2], self.n_fields, self.r)

    @property
    def Rf(self):
        return torch.exp(2 * self.log_sigma_f).clamp(min=1e-6)

    @property
    def temp(self):
        return torch.sigmoid(self.logit_temp)            # with gradient: it is learned

    observation = "independent"   # v0.12.2: "independent" (preregistered) | "curve" (see posterior_fields)

    def posterior_fields(self, Jc, ec, Jfc=None, efc=None, observation=None, scalar_rows=None):
        """Jc [k, D, r], ec [k, D]; Jfc [k, N, F, r], efc [k, N, F] (scaled field residuals; None =
        only scalars were measured). Returns m [r], Σ [r, r].

        observation (v0.12.2), which says what each context row observed:
          "independent"  the scalars and the field points are independent observations (v0.10.3-v0.12.1, the
                         preregistered model). When the scalars are summaries of the same measured curve
                         (glucose: 2-h value and iAUC), their information is counted twice.
          "curve"        a row with a measured field contributes the field ONLY: its scalars are functions of
                         that curve and add no information. A row without a field (scalar_rows[i] True and no
                         curve) contributes its scalars as an independent measurement.
        scalar_rows [k] bool (optional, "curve" mode): rows whose scalars are separate measurements."""
        I = torch.eye(self.r, dtype=Jc.dtype, device=Jc.device)
        if Jc.shape[0] == 0:
            return torch.zeros(self.r, dtype=Jc.dtype, device=Jc.device), I
        observation = observation or getattr(self, "observation", "independent")
        if observation not in ("independent", "curve"):
            raise ValueError(f"observation must be 'independent' or 'curve', not {observation!r}")
        has_f = Jfc is not None and self.n_fields
        ws = torch.ones(Jc.shape[0], dtype=Jc.dtype, device=Jc.device)
        if observation == "curve" and has_f:
            ws = (scalar_rows.to(Jc.dtype) if scalar_rows is not None else torch.zeros_like(ws))
        Ri = 1.0 / self.R.to(Jc.dtype)
        A = I + torch.einsum("k,kdr,d,kds->rs", ws, Jc, Ri, Jc)
        b = torch.einsum("k,kdr,d,kd->r", ws, Jc, Ri, ec)
        if has_f:
            wf = torch.ones(Jc.shape[0], dtype=Jc.dtype, device=Jc.device)
            if observation == "curve" and scalar_rows is not None:
                wf = 1.0 - scalar_rows.to(Jc.dtype)            # a separate scalar measurement has no curve
            w = self.temp / self.Rf.to(Jc.dtype)
            A = A + torch.einsum("k,knfr,f,knfs->rs", wf, Jfc, w, Jfc)
            b = b + torch.einsum("k,knfr,f,knf->r", wf, Jfc, w, efc)
        Sigma = torch.linalg.inv(A)
        return Sigma @ b, 0.5 * (Sigma + Sigma.T)

    @staticmethod
    def expected_gain(Jq, Sigma):
        """v0.12.2. Expected reduction of the squared error (scaled residuals) of the queries' scalars when the
        memory's mean replaces the base prediction, under the model with known parameters and noise of the
        query independent of the context:  Δ(x*, C) = tr[ J* (I − Σ_C) J*ᵀ ]  (per query; Jq [B, D, r]).
        Proof in docs/THEORY.md §2.5."""
        I = torch.eye(Sigma.shape[0], dtype=Sigma.dtype, device=Sigma.device)
        return torch.einsum("bdr,rs,bds->b", Jq, I - Sigma, Jq)

    def predictive_fields(self, Jfq, m, Sigma):
        """Mean and marginal variance [B, N, F] of the scaled field residuals."""
        mean = torch.einsum("bnfr,r->bnf", Jfq, m)
        var = torch.einsum("bnfr,rs,bnfs->bnf", Jfq, Sigma, Jfq) + self.Rf.to(Jfq.dtype)
        return mean, var


@torch.no_grad()
def base_features_tokens(agents, ds, chunk: int = 256):
    """Like base_and_features, plus the base field prediction [B, N, F] and the per-point features."""
    mus, feats, muf, toks = [], [], [], []
    B = ds["episode"].numel()
    for i in range(0, B, chunk):
        part = subset(ds, torch.arange(i, min(i + chunk, B)))
        P, F, PF, T = [], [], [], []
        for a in agents:
            a.eval()
            o = a(part)
            rep = a.representations(part)
            P.append(o["scalars"].cpu()); PF.append(o["fields"].cpu())
            F.append(rep["pooled"].cpu()); T.append(rep["tokens"].cpu())
        mus.append(torch.stack(P).mean(0)); muf.append(torch.stack(PF).mean(0))
        feats.append(torch.cat(F, -1)); toks.append(torch.cat(T, -1))
    return torch.cat(mus), torch.cat(feats), torch.cat(muf), torch.cat(toks)


def fit_bayes_field_memory(agents, train, r: int = 4, steps: int = 400, lr: float = 3e-3, seed: int = 0,
                             k_max: int = 5, observation: str = "independent") -> BayesianFieldMemory:
    """Fits J_s, J_f, the noises and τ without touching the predictor. Loss: predictive likelihood of
    the queries' scalars and fields given k measurements (scalars and fields) from the same patient.
    observation: the observation model of the context (BayesianFieldMemory.posterior_fields); it is stored in
    the memory and used again when predicting."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    mu, feats, muf, tok = base_features_tokens(agents, train)
    res, resf = train["scalars"].float() - mu, train["fields"].float() - muf
    mb = BayesianFieldMemory(feats.shape[1], res.shape[1], tok.shape[-1], resf.shape[-1], r)
    if observation != "independent":
        mb.observation = observation
    mb.f_mu.copy_(feats.mean(0)); mb.f_sd.copy_(feats.std(0).clamp(min=1e-6))
    mb.t_mu.copy_(tok.mean((0, 1))); mb.t_sd.copy_(tok.std((0, 1)).clamp(min=1e-6))
    mb.y_scale.copy_(res.std(0).clamp(min=1e-6))
    if mb.n_fields:
        mb.f_scale.copy_(resf.std((0, 1)).clamp(min=1e-6))
    e, ef = res / mb.y_scale, resf / mb.f_scale
    eps = train["episode"].unique()
    idx = {int(ep): torch.nonzero(train["episode"] == ep).flatten() for ep in eps}
    opt = torch.optim.Adam(mb.parameters(), lr=lr)
    for _ in range(steps):
        loss, n = 0.0, 0
        for ep in eps[torch.randperm(eps.numel(), generator=g)[:16]].tolist():
            ids = idx[ep][torch.randperm(idx[ep].numel(), generator=g)]
            if ids.numel() < 2:
                continue
            k = int(torch.randint(1, min(k_max, ids.numel() - 1) + 1, (1,), generator=g))
            Js, Jf = mb.J(feats[ids]), mb.Jf(tok[ids])
            m, S = mb.posterior_fields(Js[:k], e[ids[:k]], Jf[:k], ef[ids[:k]])
            mean, var = mb.predictive(Js[k:], m, S)
            loss = loss + (0.5 * ((e[ids[k:]] - mean) ** 2 / var + var.log())).mean()
            if mb.n_fields:
                mean, var = mb.predictive_fields(Jf[k:], m, S)
                loss = loss + (0.5 * ((ef[ids[k:]] - mean) ** 2 / var + var.log())).mean()
            n += 1
        loss = loss / max(n, 1)
        opt.zero_grad(); loss.backward(); opt.step()
    return mb.eval()


@torch.no_grad()
def predict_bayes_fields(mb: BayesianFieldMemory, agents, query, context=None, use_fields: bool = True):
    """Personalized prediction of scalars and fields on top of ANY base predictor, without gradients.
    Returns scalars, fields, SD of the scalars, and the base prediction of both."""
    mu_q, f_q, muf_q, t_q = base_features_tokens(agents, query)
    Jq, Jfq = mb.J(f_q), mb.Jf(t_q)
    if context is not None and context["episode"].numel():
        mu_c, f_c, muf_c, t_c = base_features_tokens(agents, context)
        ec = (context["scalars"].float() - mu_c) / mb.y_scale
        efc = (context["fields"].float() - muf_c) / mb.f_scale
        m, S = mb.posterior_fields(mb.J(f_c), ec, mb.Jf(t_c) if use_fields else None, efc)
    else:
        m, S = mb.posterior_fields(Jq[:0], torch.zeros(0, mb.n_out))
    mean, var = mb.predictive(Jq, m, S)
    meanf, _ = mb.predictive_fields(Jfq, m, S)
    return {"scalars": mu_q + mean * mb.y_scale, "std": var.sqrt() * mb.y_scale,
            "fields": muf_q + meanf * mb.f_scale, "base": mu_q, "base_fields": muf_q, "m": m, "Sigma": S}
