"""Memoria bayesiana de bajo rango (v0.10): lo que la memoria SABE de un paciente, con su incertidumbre.

Modelo. Para un paciente p con estado latente z_p ∈ R^r (lo que no se ve: parámetros celulares ocultos),

        y(x) = μ(x) + J(x) z_p + ε,        z_p ~ N(0, I),   ε ~ N(0, R),

donde μ(x) es la predicción del ensamble sin mediciones del paciente, J(x) ∈ R^{D×r} una matriz de
sensibilidad aprendida (función de los rasgos congelados de los agentes) y R = diag(σ²) el ruido.
Todo se expresa en unidades de la escala de los residuos, así que el prior N(0, I) no pierde generalidad.

Con k mediciones {(x_i, y_i)} y residuos e_i = y_i - μ(x_i), la posterior es gaussiana y cerrada:

        Σ_k = ( I + Σ_i J_iᵀ R⁻¹ J_i )⁻¹,        m_k = Σ_k Σ_i J_iᵀ R⁻¹ e_i,
        ŷ(x*) = μ(x*) + J* m_k,                  Cov[y(x*)] = J* Σ_k J*ᵀ + R.

Propiedades que se prueban (tests/test_v0100.py):
  1. Σ_k ⪯ Σ_{k-1}: ninguna medición aumenta la incertidumbre posterior (dentro del modelo).
  2. La actualización recursiva tipo Kalman coincide con la fórmula por lotes y no depende del orden.
  3. Sin mediciones se recupera la predicción base: no hay reentrenamiento ni pasos de gradiente.

Diseño de mediciones (qué medirle a un paciente):
  - D-óptimo: ganancia de información sobre z,  EIG(x) = ½ log det( I + Σ^{1/2} J_xᵀ R⁻¹ J_x Σ^{1/2} ).
  - Orientado a un objetivo G (p. ej. la predicción en las condiciones de interés x*), con g = J*:
        Δ_G(x) = tr[ J* Σ J_xᵀ (J_x Σ J_xᵀ + R)⁻¹ J_x Σ J*ᵀ ]      (reducción de varianza de G)
    y adquisición  a(x) = Δ_G(x) / C(x)^λ,  con C el costo de la medición.

Límites, dichos de entrada: es un modelo lineal-gaussiano sobre rasgos aprendidos. Σ mide la incertidumbre
DENTRO del modelo; si el modelo está mal especificado, medir más no garantiza menos error. Las coordenadas
de z no son rigidez ni agregación: no tienen significado físico sin supervisión que las identifique.
"""
import math

import torch
import torch.nn as nn

from .dominios.base import subset


class MemoriaBayesiana(nn.Module):
    def __init__(self, d_feat: int, n_out: int, r: int = 4, hidden: int = 64):
        super().__init__()
        self.r, self.n_out = r, n_out
        self.jnet = nn.Sequential(nn.Linear(d_feat, hidden), nn.GELU(), nn.Linear(hidden, n_out * r))
        self.log_sigma = nn.Parameter(torch.zeros(n_out))            # ruido por salida, en unidades escaladas
        self.register_buffer("f_mu", torch.zeros(d_feat))
        self.register_buffer("f_sd", torch.ones(d_feat))
        self.register_buffer("y_scale", torch.ones(n_out))

    # ------------------------------------------------------------------ piezas del modelo
    def J(self, feats):
        return self.jnet((feats - self.f_mu) / self.f_sd).view(-1, self.n_out, self.r)

    @property
    def R(self):
        return torch.exp(2 * self.log_sigma).clamp(min=1e-6)        # varianzas [D]

    def posterior(self, Jc, ec):
        """Jc [k, D, r], ec [k, D] (residuos escalados). Devuelve m [r], Σ [r, r]."""
        I = torch.eye(self.r, dtype=Jc.dtype, device=Jc.device)
        if Jc.shape[0] == 0:
            return torch.zeros(self.r, dtype=Jc.dtype, device=Jc.device), I
        Ri = 1.0 / self.R.to(Jc.dtype)
        A = I + torch.einsum("kdr,d,kds->rs", Jc, Ri, Jc)
        Sigma = torch.linalg.inv(A)
        m = Sigma @ torch.einsum("kdr,d,kd->r", Jc, Ri, ec)
        return m, 0.5 * (Sigma + Sigma.T)

    def kalman_update(self, m, Sigma, Jx, ex):
        """Una medición más (Jx [D, r], ex [D]): actualización recursiva, sin volver a los datos anteriores."""
        S = Jx @ Sigma @ Jx.T + torch.diag(self.R.to(Jx.dtype))
        K = Sigma @ Jx.T @ torch.linalg.inv(S)
        m2 = m + K @ (ex - Jx @ m)
        S2 = Sigma - K @ Jx @ Sigma
        return m2, 0.5 * (S2 + S2.T)

    def predictive(self, Jq, m, Sigma):
        """Media [B, D] y varianza marginal [B, D] de los residuos escalados en las consultas."""
        mean = torch.einsum("bdr,r->bd", Jq, m)
        var = torch.einsum("bdr,rs,bds->bd", Jq, Sigma, Jq) + self.R.to(Jq.dtype)
        return mean, var

    # ------------------------------------------------------------------ diseño de mediciones
    def eig(self, Sigma, Jx):
        """Ganancia de información esperada sobre z al medir en x (Jx [D, r]) dado Σ."""
        L = torch.linalg.cholesky(Sigma + 1e-9 * torch.eye(self.r, dtype=Sigma.dtype))
        M = L.T @ Jx.T @ torch.diag(1.0 / self.R.to(Jx.dtype)) @ Jx @ L
        return 0.5 * torch.logdet(torch.eye(self.r, dtype=Sigma.dtype) + M)

    def delta_G(self, Sigma, Jx, Jt):
        """Reducción de la varianza total del objetivo (Jt [T, D, r]) al medir en x (Jx [D, r])."""
        S = Jx @ Sigma @ Jx.T + torch.diag(self.R.to(Jx.dtype))
        C = torch.einsum("tdr,rs->tds", Jt, Sigma) @ Jx.T                     # [T, D, D]
        return torch.einsum("tde,ef,tdf->", C, torch.linalg.inv(S), C)

    def posterior_after(self, Sigma, Jx):
        """Σ tras medir en x: no depende del valor que se mida (modelo lineal-gaussiano)."""
        S = Jx @ Sigma @ Jx.T + torch.diag(self.R.to(Jx.dtype))
        S2 = Sigma - Sigma @ Jx.T @ torch.linalg.inv(S) @ Jx @ Sigma
        return 0.5 * (S2 + S2.T)


# ---------------------------------------------------------------------------------------------- rasgos
@torch.no_grad()
def base_and_features(agents, ds, chunk: int = 256):
    """μ(x): media de los agentes SIN contexto [B, D]; rasgos: estados globales concatenados [B, Σ d_a]."""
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


def fit_memoria_bayes(agents, train, r: int = 4, steps: int = 400, lr: float = 3e-3, seed: int = 0,
                      k_max: int = 5, verbose: bool = False) -> MemoriaBayesiana:
    """Ajusta J y el ruido con los episodios de entrenamiento, sin tocar los agentes.
    Pérdida: verosimilitud predictiva gaussiana de las consultas de cada episodio dadas k mediciones
    al azar del mismo episodio (k entre 1 y k_max): se entrena exactamente lo que luego se usa."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    mu, feats = base_and_features(agents, train)
    y = train["scalars"].float()
    res = y - mu
    mb = MemoriaBayesiana(feats.shape[1], y.shape[1], r)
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
            print(f"  memoria bayesiana, paso {step}: NLL {float(loss):.4f}", flush=True)
    return mb.eval()


@torch.no_grad()
def choose_measurements(mb: MemoriaBayesiana, J_pool, J_target=None, n: int = 2, cost=None, lam: float = 1.0,
                        criterion: str = "objetivo", Sigma=None, generator=None):
    """Elige n mediciones del conjunto candidato, una a una (voraz), sin necesitar sus valores.
    criterion: "objetivo" (Δ_G / C^λ; necesita J_target), "d_optimo" (EIG / C^λ) o "aleatorio".
    Devuelve los índices elegidos y la Σ resultante."""
    Sigma = torch.eye(mb.r, dtype=J_pool.dtype) if Sigma is None else Sigma
    cost = torch.ones(J_pool.shape[0]) if cost is None else torch.as_tensor(cost, dtype=torch.float32)
    libres, elegidos = list(range(J_pool.shape[0])), []
    for _ in range(min(n, len(libres))):
        if criterion == "aleatorio":
            j = libres[int(torch.randint(len(libres), (1,), generator=generator))]
        else:
            if criterion == "objetivo":
                if J_target is None:
                    raise ValueError("el criterio 'objetivo' necesita J_target")
                val = [float(mb.delta_G(Sigma, J_pool[i], J_target)) for i in libres]
            elif criterion == "d_optimo":
                val = [float(mb.eig(Sigma, J_pool[i])) for i in libres]
            else:
                raise ValueError(f"criterio desconocido: {criterion}")
            j = libres[max(range(len(libres)), key=lambda t: val[t] / float(cost[libres[t]]) ** lam)]
        elegidos.append(j)
        libres.remove(j)
        Sigma = mb.posterior_after(Sigma, J_pool[j])
    return elegidos, Sigma


# ------------------------------------------------------------------------------- campos (v0.10.3)
class MemoriaBayesianaCampos(MemoriaBayesiana):
    """La misma memoria, con los CAMPOS como observaciones y como predicción (v0.10.3).

    El estado latente del paciente es uno solo y explica a la vez los escalares y los campos:

        s(x)   = μ_s(x)   + J_s(x) z_p + ε_s,          ε_s ~ N(0, R)
        f(x)_n = μ_f(x)_n + J_f(x)_n z_p + ε_f,        ε_f ~ N(0, σ_f²)      (un término por punto n)

    con J_f función de los rasgos POR PUNTO del predictor. La posterior sigue siendo cerrada:

        Σ_k = ( I + Σ_i J_sᵀ R⁻¹ J_s + τ Σ_i Σ_n J_fᵀ J_f / σ_f² )⁻¹.

    τ ∈ (0, 1] atempera la verosimilitud de los campos: los residuos de puntos vecinos están
    correlacionados y tratarlos como independientes haría la posterior demasiado segura. τ se aprende
    con la verosimilitud predictiva. Como τ > 0, Σ_k ⪯ Σ_{k-1} se conserva.
    No depende de la arquitectura del predictor: solo de que exponga `representations`."""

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
        return torch.sigmoid(self.logit_temp)            # con gradiente: se aprende

    def posterior_campos(self, Jc, ec, Jfc=None, efc=None):
        """Jc [k, D, r], ec [k, D]; Jfc [k, N, F, r], efc [k, N, F] (residuos de campo escalados; None =
        solo se midieron escalares). Devuelve m [r], Σ [r, r]."""
        I = torch.eye(self.r, dtype=Jc.dtype, device=Jc.device)
        if Jc.shape[0] == 0:
            return torch.zeros(self.r, dtype=Jc.dtype, device=Jc.device), I
        Ri = 1.0 / self.R.to(Jc.dtype)
        A = I + torch.einsum("kdr,d,kds->rs", Jc, Ri, Jc)
        b = torch.einsum("kdr,d,kd->r", Jc, Ri, ec)
        if Jfc is not None and self.n_fields:
            w = self.temp / self.Rf.to(Jc.dtype)
            A = A + torch.einsum("knfr,f,knfs->rs", Jfc, w, Jfc)
            b = b + torch.einsum("knfr,f,knf->r", Jfc, w, efc)
        Sigma = torch.linalg.inv(A)
        return Sigma @ b, 0.5 * (Sigma + Sigma.T)

    def predictive_campos(self, Jfq, m, Sigma):
        """Media y varianza marginal [B, N, F] de los residuos de campo escalados."""
        mean = torch.einsum("bnfr,r->bnf", Jfq, m)
        var = torch.einsum("bnfr,rs,bnfs->bnf", Jfq, Sigma, Jfq) + self.Rf.to(Jfq.dtype)
        return mean, var


@torch.no_grad()
def base_features_tokens(agents, ds, chunk: int = 256):
    """Como base_and_features, más la predicción base de campos [B, N, F] y los rasgos por punto."""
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


def fit_memoria_bayes_campos(agents, train, r: int = 4, steps: int = 400, lr: float = 3e-3, seed: int = 0,
                             k_max: int = 5) -> MemoriaBayesianaCampos:
    """Ajusta J_s, J_f, los ruidos y τ sin tocar el predictor. Pérdida: verosimilitud predictiva de
    escalares y campos de las consultas dadas k mediciones (escalares y campos) del mismo paciente."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    mu, feats, muf, tok = base_features_tokens(agents, train)
    res, resf = train["scalars"].float() - mu, train["fields"].float() - muf
    mb = MemoriaBayesianaCampos(feats.shape[1], res.shape[1], tok.shape[-1], resf.shape[-1], r)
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
            m, S = mb.posterior_campos(Js[:k], e[ids[:k]], Jf[:k], ef[ids[:k]])
            mean, var = mb.predictive(Js[k:], m, S)
            loss = loss + (0.5 * ((e[ids[k:]] - mean) ** 2 / var + var.log())).mean()
            if mb.n_fields:
                mean, var = mb.predictive_campos(Jf[k:], m, S)
                loss = loss + (0.5 * ((ef[ids[k:]] - mean) ** 2 / var + var.log())).mean()
            n += 1
        loss = loss / max(n, 1)
        opt.zero_grad(); loss.backward(); opt.step()
    return mb.eval()


@torch.no_grad()
def predecir_bayes_campos(mb: MemoriaBayesianaCampos, agents, consulta, contexto=None, usar_campos: bool = True):
    """Predicción personalizada de escalares y campos sobre CUALQUIER predictor base, sin gradiente.
    Devuelve escalares, campos, desviación de los escalares, y la predicción base de ambos."""
    mu_q, f_q, muf_q, t_q = base_features_tokens(agents, consulta)
    Jq, Jfq = mb.J(f_q), mb.Jf(t_q)
    if contexto is not None and contexto["episode"].numel():
        mu_c, f_c, muf_c, t_c = base_features_tokens(agents, contexto)
        ec = (contexto["scalars"].float() - mu_c) / mb.y_scale
        efc = (contexto["fields"].float() - muf_c) / mb.f_scale
        m, S = mb.posterior_campos(mb.J(f_c), ec, mb.Jf(t_c) if usar_campos else None, efc)
    else:
        m, S = mb.posterior_campos(Jq[:0], torch.zeros(0, mb.n_out))
    mean, var = mb.predictive(Jq, m, S)
    meanf, _ = mb.predictive_campos(Jfq, m, S)
    return {"escalares": mu_q + mean * mb.y_scale, "desviacion": var.sqrt() * mb.y_scale,
            "campos": muf_q + meanf * mb.f_scale, "base": mu_q, "base_campos": muf_q, "m": m, "Sigma": S}
