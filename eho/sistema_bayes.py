"""La memoria bayesiana como sistema completo (v0.10.4): predicción, certificado y centinela.

Hasta la v0.10.3 la memoria bayesiana era un predictor aparte: sin abstención certificada, sin centinela
y, dentro de `Gemelo`, solo de escalares. Aquí se le dan las dos piezas que la hacen utilizable:

1. CERTIFICADO (Learn-then-Test, el mismo procedimiento que la colmena; eho/colony.py). La señal de
   confianza es la incertidumbre predictiva de la propia posterior,
        apoyo(x*) = - mean_D  sd(x*)_d / t_d,         sd² = J* Σ_k J*ᵀ + R   (en unidades de la tolerancia t)
   y, con senal="bayes+ensamble", también el desacuerdo entre agentes de la predicción base
   (con "+contexto", además, inflada por la sorpresa del contexto; ver inflar_por_contexto):
        sd² = J* Σ_k J*ᵀ + R + Var_agentes[μ_a(x*)].
   Garantía (con probabilidad ≥ 1 - δ sobre la calibración):
        P( mean_D |ŷ - y| / t > tolerancia  |  aceptada ) ≤ riesgo,
   para el protocolo calibrado: k mediciones de contexto al azar del mismo paciente y una consulta por
   paciente. Un certificado por k. Como en la colmena, la rejilla de umbrales sale de una referencia
   AJENA a la calibración (la validación).

2. CENTINELA. Sorpresa estandarizada con la predictiva posterior (la incertidumbre ESPERADA del modelo,
   que ya incluye lo que el contexto enseñó del paciente):
        z_i = mean_D (y_i - ŷ_i)² / var_i,
   promediada en las mediciones del paciente que no se usaron de contexto. p-valor conformal por paciente
   frente a pacientes de calibración: P(alarma | paciente conocido) ≤ α bajo intercambiabilidad.

Ambos quedan ligados a la huella SHA-256 de los agentes Y de la memoria: si cualquiera cambia, se niegan
a decidir. Ninguno depende de la arquitectura del predictor base.
"""
from __future__ import annotations

import torch

from .dominios.base import subset
from .memoria_bayes import MemoriaBayesianaCampos
from .colony import ltt_grid, ltt_threshold

SENALES = ("bayes", "bayes+ensamble", "bayes+contexto", "bayes+ensamble+contexto")


def inflar_por_contexto(desviacion, z):
    """Señal "+contexto" (v0.10.4): razón de Birge. Si la memoria describe bien al paciente, la sorpresa
    media z de sus mediciones de contexto (residuo² / varianza predictiva, dejando una fuera) vale ≈ 1; si
    vale más, la incertidumbre predicha es optimista PARA ESTE PACIENTE y se infla la varianza por
    max(1, z). Sin parámetros que estimar: no toca la validez del certificado. z = NaN (sin contexto): igual."""
    if z is None or z != z:
        return desviacion
    return desviacion * max(1.0, float(z)) ** 0.5


def huella_sistema(agents, mb, protocolo=None) -> str:
    from .centinela import huella_agentes
    return huella_agentes(list(agents) + [mb], protocolo)


# --------------------------------------------------------------------------------------------- rasgos
@torch.no_grad()
def rasgos(mb, agents, ds, chunk: int = 256):
    """Todo lo que la memoria necesita de un conjunto, en un solo paso por agente:
    mu [B, D] (media de los agentes), disp [B, D] (varianza entre agentes), J [B, D, r] y, si la memoria
    es de campos, muf [B, N, F] y Jf [B, N, F, r]."""
    campos = isinstance(mb, MemoriaBayesianaCampos)
    out = {k: [] for k in ("mu", "disp", "J", "muf", "Jf")}
    B = ds["episode"].numel()
    for i in range(0, B, chunk):
        part = subset(ds, torch.arange(i, min(i + chunk, B)))
        P, F, PF, T = [], [], [], []
        for a in agents:
            a.eval()
            o, rep = a(part), a.representations(part)
            P.append(o["scalars"].cpu()); F.append(rep["pooled"].cpu())
            if campos:
                PF.append(o["fields"].cpu()); T.append(rep["tokens"].cpu())
        P = torch.stack(P)
        out["mu"].append(P.mean(0))
        out["disp"].append(P.var(0, unbiased=False))
        out["J"].append(mb.J(torch.cat(F, -1)))
        if campos:
            out["muf"].append(torch.stack(PF).mean(0)); out["Jf"].append(mb.Jf(torch.cat(T, -1)))
    return {k: torch.cat(v) for k, v in out.items() if v}


@torch.no_grad()
def posterior_de(mb, R, y, ctx, yf=None, usar_campos: bool = True):
    """Posterior (m, Σ) con las mediciones de índices ctx (de un mismo paciente)."""
    ec = (y[ctx].float() - R["mu"][ctx]) / mb.y_scale
    if isinstance(mb, MemoriaBayesianaCampos):
        if usar_campos and yf is not None and "Jf" in R:
            efc = (yf[ctx].float() - R["muf"][ctx]) / mb.f_scale
            return mb.posterior_campos(R["J"][ctx], ec, R["Jf"][ctx], efc)
        return mb.posterior_campos(R["J"][ctx], ec)
    return mb.posterior(R["J"][ctx], ec)


@torch.no_grad()
def predictiva_de(mb, R, q, m, S, senal: str = "bayes"):
    """Media y desviación (unidades físicas) de los escalares en los índices q; con campos si los hay."""
    mean, var = mb.predictive(R["J"][q], m, S)
    var = var * mb.y_scale ** 2
    if senal not in SENALES:
        raise ValueError(f"señal desconocida: {senal} (use {SENALES})")
    if "ensamble" in senal:
        var = var + R["disp"][q]
    out = {"escalares": R["mu"][q] + mean * mb.y_scale, "desviacion": var.sqrt(), "base": R["mu"][q],
           "dispersion_agentes": R["disp"][q].sqrt()}
    if "Jf" in R:
        mf, vf = mb.predictive_campos(R["Jf"][q], m, S)
        out.update(campos=R["muf"][q] + mf * mb.f_scale, desviacion_campos=vf.sqrt() * mb.f_scale,
                   base_campos=R["muf"][q])
    return out


def _partir(ds, k: int, seed: int, n_consultas: int | None = 1):
    """Por paciente: k mediciones de contexto al azar y n_consultas de las restantes (None = todas).
    Pacientes con menos de k + 1 mediciones se omiten. Devuelve una lista de (ctx, consultas)."""
    g = torch.Generator().manual_seed(seed)
    partes = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        if ids.numel() < k + 1:
            continue
        ids = ids[torch.randperm(ids.numel(), generator=g)]
        resto = ids[k:] if n_consultas is None else ids[k:k + n_consultas]
        partes.append((ids[:k], resto))
    return partes


# ------------------------------------------------------------------------------- centinela del contexto
@torch.no_grad()
def sorpresa_contexto(mb, R, y, ctx, yf=None, usar_campos: bool = True) -> float:
    """Sorpresa de las k mediciones de contexto entre sí, dejando una fuera (no depende del orden):
    cada medición i se predice con la posterior de las demás y z_i = mean (residuo² / varianza predictiva),
    de escalares y, si la memoria es de campos, también de campos. Devuelve la media de z_i (NaN si k = 0).
    Usa solo lo que se tiene al predecir: el contexto."""
    k = int(ctx.numel())
    if k == 0:
        return float("nan")
    campos = usar_campos and yf is not None and "Jf" in R
    zs = []
    for i in range(k):
        resto, uno = torch.cat([ctx[:i], ctx[i + 1:]]), ctx[i:i + 1]
        m, S = posterior_de(mb, R, y, resto, yf, usar_campos)
        mean, var = mb.predictive(R["J"][uno], m, S)
        res = (y[uno].float() - R["mu"][uno]) / mb.y_scale - mean
        z = (res ** 2 / var).mean()
        if campos:
            mf, vf = mb.predictive_campos(R["Jf"][uno], m, S)
            rf = (yf[uno].float() - R["muf"][uno]) / mb.f_scale - mf
            z = 0.5 * (z + (rf ** 2 / vf).mean())
        zs.append(float(z))
    return sum(zs) / k


class CentinelaContexto:
    """Centinela que decide con las MISMAS k mediciones que se usan para predecir (v0.10.4, regla
    compuesta). p-valor conformal de sorpresa_contexto frente a pacientes de calibración con el mismo k:
    P(p ≤ α | paciente conocido) ≤ α. Sin contexto (k = 0) no hay evidencia y no se usa."""

    def __init__(self, k: int, alpha: float = 0.1, usar_campos: bool = True):
        if k < 1:
            raise ValueError("el centinela del contexto necesita al menos una medición (k ≥ 1)")
        self.k, self.alpha, self.usar_campos = int(k), alpha, usar_campos
        self.cal, self.huella = None, None

    def fit(self, mb, agents, calib, seed: int = 0):
        R = rasgos(mb, agents, calib)
        z = [sorpresa_contexto(mb, R, calib["scalars"], ctx, calib.get("fields"), self.usar_campos)
             for ctx, _ in _partir(calib, self.k, seed)]
        self.cal = torch.tensor(z).sort().values
        if self.cal.numel() < 1.0 / self.alpha - 1:
            raise ValueError(f"centinela del contexto: {self.cal.numel()} pacientes no bastan para α = {self.alpha}")
        self.huella = huella_sistema(agents, mb, self.descripcion())
        return self

    def descripcion(self):
        return {"k": self.k, "alpha": self.alpha, "usar_campos": self.usar_campos, "tipo": "contexto"}

    def pvalor(self, z: float) -> float:
        if z != z:
            return float("nan")
        n = self.cal.numel()
        ge = n - int(torch.searchsorted(self.cal, torch.tensor([float(z)]), right=False))
        return (ge + 1.0) / (n + 1.0)

    def vigente(self, agents, mb) -> bool:
        return self.huella is not None and self.huella == huella_sistema(agents, mb, self.descripcion())

    def a_estado(self):
        import json
        return {"desc_json": json.dumps(self.descripcion()), "cal": self.cal.clone(), "huella": self.huella or ""}

    @classmethod
    def de_estado(cls, e):
        import json
        d = json.loads(e["desc_json"])
        c = cls(d["k"], d["alpha"], d["usar_campos"])
        c.cal, c.huella = e["cal"], e["huella"] or None
        return c


# ------------------------------------------------------------------------------------------ certificado
APOYO_ALARMA = -1e9          # apoyo de una consulta cuyo paciente hizo saltar al centinela: ningún umbral de la
                             # rejilla lo admite (se acotan a APOYO_ALARMA / 2)


class CertificadoBayes:
    """Abstención certificada (LTT) para la predicción de la memoria bayesiana con k mediciones."""

    def __init__(self, k: int, riesgo: float = 0.1, delta: float = 0.1, tolerancia: float = 1.0,
                 escala_falla=None, senal: str = "bayes", usar_campos: bool = True, centinela=None):
        """centinela (v0.10.4): un CentinelaContexto con el mismo k, ya calibrado con OTROS pacientes. Si se
        da, la regla es COMPUESTA: se acepta solo si el centinela no alarma y el apoyo supera el umbral, y el
        umbral se certifica con esa misma regla, así que la garantía LTT vale para la decisión compuesta."""
        if senal not in SENALES:
            raise ValueError(f"señal desconocida: {senal} (use {SENALES})")
        self.k, self.riesgo, self.delta, self.tolerancia, self.senal = int(k), riesgo, delta, tolerancia, senal
        self.usar_campos, self.centinela = usar_campos, centinela
        if centinela is not None and centinela.k != self.k:
            raise ValueError("el centinela del contexto debe tener el mismo k que el certificado")
        self.escala_falla = torch.as_tensor(escala_falla, dtype=torch.float32)
        self.umbral, self.info, self.huella = float("inf"), {"certificado": False}, None

    def apoyo(self, desviacion, p_centinela=None):
        a = -(desviacion / self.escala_falla).mean(-1)
        if self.centinela is not None:
            alarma = p_centinela is not None and p_centinela == p_centinela and p_centinela <= self.centinela.alpha
            if alarma:
                a = torch.full_like(a, APOYO_ALARMA)
        return a

    def p_centinela(self, mb, R, y, ctx, yf=None):
        if self.centinela is None:
            return None
        return self.centinela.pvalor(sorpresa_contexto(mb, R, y, ctx, yf, self.centinela.usar_campos))

    def falla(self, pred, y):
        return ((pred - y).abs() / self.escala_falla).mean(-1) > self.tolerancia

    @torch.no_grad()
    def _protocolo(self, mb, agents, ds, seed):
        R = rasgos(mb, agents, ds)
        A, Fa = [], []
        for ctx, q in _partir(ds, self.k, seed):
            m, S = posterior_de(mb, R, ds["scalars"], ctx, ds.get("fields"), self.usar_campos)
            p = predictiva_de(mb, R, q, m, S, self.senal)
            if "contexto" in self.senal:
                z = sorpresa_contexto(mb, R, ds["scalars"], ctx, ds.get("fields"), self.usar_campos)
                p["desviacion"] = inflar_por_contexto(p["desviacion"], z)
            pc = self.p_centinela(mb, R, ds["scalars"], ctx, ds.get("fields"))
            A.append(self.apoyo(p["desviacion"], pc)); Fa.append(self.falla(p["escalares"], ds["scalars"][q].float()))
        if not A:
            raise ValueError(f"ningún paciente tiene k + 1 = {self.k + 1} mediciones")
        return torch.cat(A), torch.cat(Fa)

    def fit(self, mb, agents, referencia, calib, seed: int = 0):
        """referencia: fija la rejilla de umbrales (ajena a la calibración). calib: otros pacientes."""
        from .dominios import assert_disjoint
        assert_disjoint(referencia, calib, "referencia y calibración del certificado bayesiano")
        if self.centinela is not None and not self.centinela.vigente(agents, mb):
            raise RuntimeError("el centinela del contexto no está calibrado con estos agentes y esta memoria")
        a0, f0 = self._protocolo(mb, agents, referencia, seed)
        a, f = self._protocolo(mb, agents, calib, seed + 1)
        rejilla = ltt_grid(a0, a.numel(), self.riesgo, self.delta, reference_fail=f0)
        if self.centinela is not None:
            # regla compuesta: ningún umbral puede admitir a un paciente con alarma. Es una transformación
            # fija de la rejilla (decidida antes de ver la calibración), así que la secuencia sigue siendo válida
            rejilla = sorted({max(float(x), APOYO_ALARMA / 2) for x in rejilla}, reverse=True)
        self.umbral, self.info = ltt_threshold(a, f, self.riesgo, self.delta, grid=rejilla)
        self.info["tasa_fallo_sin_abstencion"] = float(f.float().mean())
        self.huella = huella_sistema(agents, mb, self.descripcion())
        return self

    def descripcion(self):
        return {"k": self.k, "riesgo": self.riesgo, "delta": self.delta, "tolerancia": self.tolerancia,
                "senal": self.senal, "usar_campos": self.usar_campos,
                "escala_falla": [round(float(x), 8) for x in self.escala_falla.flatten()],
                "centinela": self.centinela.descripcion() if self.centinela is not None else None,
                "centinela_huella": self.centinela.huella if self.centinela is not None else None,
                "seleccion_contexto": "k mediciones al azar del paciente", "unidad": "una consulta por paciente"}

    def aceptar(self, desviacion, agents, mb, p_centinela=None):
        """Bool por consulta. Falso si no hay certificado o si agentes o memoria cambiaron. Con regla
        compuesta, p_centinela es el p-valor del centinela del contexto para este paciente."""
        ok = self.apoyo(desviacion, p_centinela) >= self.umbral
        vigente = self.info.get("certificado", False) and self.huella == huella_sistema(agents, mb, self.descripcion())
        return ok if vigente else torch.zeros_like(ok)

    # persistencia sin pickle
    def a_estado(self):
        import json
        return {"desc_json": json.dumps(self.descripcion()), "umbral": float(self.umbral),
                "info_json": json.dumps(self.info), "huella": self.huella or "",
                "escala_falla": self.escala_falla.clone(),
                "centinela": self.centinela.a_estado() if self.centinela is not None else {}}

    @classmethod
    def de_estado(cls, e):
        import json
        d = json.loads(e["desc_json"])
        cen = CentinelaContexto.de_estado(e["centinela"]) if e.get("centinela") else None
        c = cls(d["k"], d["riesgo"], d["delta"], d["tolerancia"], e["escala_falla"], d["senal"], d["usar_campos"], cen)
        c.umbral, c.info, c.huella = float(e["umbral"]), json.loads(e["info_json"]), e["huella"] or None
        return c


# --------------------------------------------------------------------------------------------- centinela
class CentinelaBayes:
    """¿Es este paciente compatible con lo conocido? p-valor conformal de la sorpresa estandarizada
    media de sus mediciones, con k de ellas como contexto (k = 0: solo la predicción base)."""

    def __init__(self, k: int = 2, alpha: float = 0.05, usar_campos: bool = True):
        self.k, self.alpha, self.usar_campos = int(k), alpha, usar_campos
        self.cal_ep, self.huella = None, None

    @torch.no_grad()
    def puntuaciones(self, mb, agents, ds, seed: int = 0):
        """Sorpresa media por paciente (NaN si no hay mediciones fuera del contexto) y sus episodios."""
        R = rasgos(mb, agents, ds)
        eps = ds["episode"].unique()
        z = torch.full((eps.numel(),), float("nan"))
        partes = {int(ds["episode"][c[0] if c.numel() else q[0]]): (c, q) for c, q in _partir(ds, self.k, seed, None)}
        for i, e in enumerate(eps.tolist()):
            if e not in partes:
                continue
            ctx, q = partes[e]
            m, S = posterior_de(mb, R, ds["scalars"], ctx, ds.get("fields"), self.usar_campos)
            mean, var = mb.predictive(R["J"][q], m, S)
            res = (ds["scalars"][q].float() - R["mu"][q]) / mb.y_scale - mean
            z[i] = (res ** 2 / var).mean()
        return z, eps

    def fit(self, mb, agents, calib, seed: int = 0):
        z, _ = self.puntuaciones(mb, agents, calib, seed)
        self.cal_ep = z[~torch.isnan(z)].sort().values
        if self.cal_ep.numel() < 1.0 / self.alpha - 1:
            raise ValueError(f"centinela: {self.cal_ep.numel()} pacientes de calibración no bastan para α = {self.alpha}")
        self.huella = huella_sistema(agents, mb, self.descripcion())
        return self

    def descripcion(self):
        return {"k": self.k, "alpha": self.alpha, "usar_campos": self.usar_campos}

    def pvalores(self, mb, agents, ds, seed: int = 0):
        if self.huella is None or self.huella != huella_sistema(agents, mb, self.descripcion()):
            raise RuntimeError("centinela bayesiano: agentes o memoria cambiaron desde la calibración; recalibre")
        z, eps = self.puntuaciones(mb, agents, ds, seed)
        n = self.cal_ep.numel()
        ge = n - torch.searchsorted(self.cal_ep, torch.nan_to_num(z, nan=0.0), right=False)
        p = (ge.float() + 1.0) / (n + 1.0)
        return torch.where(torch.isnan(z), torch.full_like(p, float("nan")), p), eps

    def estados(self, mb, agents, ds, seed: int = 0):
        p, eps = self.pvalores(mb, agents, ds, seed)
        return ["evidencia_insuficiente" if x != x else ("fuera_de_dominio" if x <= self.alpha else "compatible")
                for x in p.tolist()], p, eps

    def a_estado(self):
        import json
        return {"desc_json": json.dumps(self.descripcion()), "cal_ep": self.cal_ep.clone(), "huella": self.huella or ""}

    @classmethod
    def de_estado(cls, e):
        import json
        d = json.loads(e["desc_json"])
        c = cls(d["k"], d["alpha"], d["usar_campos"])
        c.cal_ep, c.huella = e["cal_ep"], e["huella"] or None
        return c
