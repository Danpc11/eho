"""Líneas base de operador (v0.10.2): FNO, DeepONet, Transolver y MLP por punto.

Todas usan la interfaz de datos del EHO (eho/dominios/base.py) y devuelven lo mismo que el modelo
central, {"fields": [B, N, n_fields], "scalars": [B, n_scalars]}, de modo que se entrenan con la misma
pérdida, se evalúan con las mismas funciones y se ajustan por paciente con `baselines.finetune_fewshot`.

Son implementaciones PROPIAS y compactas de cada arquitectura, del tamaño del EHO (decenas de miles de
parámetros), no los códigos oficiales. Sirven para saber si el EHO compite en igualdad de datos y de
presupuesto; para el artículo hay que añadir los códigos de referencia con sus hiperparámetros.

    FNO1d       Li et al. 2021. Capas de Fourier sobre una malla 1D uniforme. Exige `dominio.malla_regular`.
    DeepONet    Lu et al. 2021. Rama (la función de entrada) por tronco (la coordenada de consulta).
    Transolver  Wu et al. 2024. Rebanado físico + atención entre rebanadas, en varias capas.
    PointMLP    MLP por punto con un resumen global: el suelo de la comparación.

Ninguna tiene memoria ni lee contexto: con k mediciones del paciente solo pueden adaptarse por ajuste fino.
"""
import time

import torch
import torch.nn as nn

from . import to_device
from .model import sample_losses
from .slicing import PhysicsSlicing
from .train_central import episode_batches


def _mlp(i, h, o, capas=2):
    mods, d = [], i
    for _ in range(capas):
        mods += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*mods, nn.Linear(d, o))


class Operador(nn.Module):
    """Base común: mueve el lote al dispositivo, une puntos y condiciones, y aplica las restricciones
    del dominio a los escalares (las mismas que el EHO)."""
    nombre = "operador"

    def __init__(self, dominio):
        super().__init__()
        self.dominio = dominio
        self.memory = None                       # para las funciones de evaluación compartidas con el EHO

    @property
    def device(self):
        return next(self.parameters()).device

    def entrada(self, batch):
        pts, cond = batch["points"], batch["cond"]
        return torch.cat([pts, cond.unsqueeze(1).expand(pts.shape[0], pts.shape[1], -1)], -1)

    def forward(self, batch, context=None, **_):
        batch = to_device(batch, self.device)
        fields, scal = self.operador(batch)
        self._rasgos = tuple(t.detach() for t in self._rasgos)     # sin grafo: el modelo debe poder copiarse
        return {"fields": fields, "scalars": self.dominio.postprocess(scal)}

    @torch.no_grad()
    def representations(self, batch):
        """Rasgos internos, como EHOCentral.representations: "pooled" [B, d] (resumen global) y "tokens"
        [B, N, d'] (por punto). Los usa la memoria bayesiana, que así se monta sobre cualquier operador."""
        self(batch)
        tok, pooled = self._rasgos
        return {"pooled": pooled, "tokens": tok}


class PointMLP(Operador):
    nombre = "mlp_por_punto"

    def __init__(self, dominio, d: int = 128):
        super().__init__(dominio)
        i = dominio.d_point + dominio.d_cond
        self.enc = _mlp(i, d, d)
        self.f = _mlp(2 * d, d, dominio.n_fields)
        self.s = _mlp(d + dominio.d_cond, d, dominio.n_scalars)

    def operador(self, b):
        h = self.enc(self.entrada(b))
        g = h.mean(1)
        self._rasgos = (h, g)
        return self.f(torch.cat([h, g.unsqueeze(1).expand_as(h)], -1)), self.s(torch.cat([g, b["cond"]], -1))


class _CapaFourier(nn.Module):
    def __init__(self, d, modos):
        super().__init__()
        self.modos = modos
        self.w = nn.Parameter(torch.randn(d, d, modos, dtype=torch.cfloat) / d)
        self.local = nn.Conv1d(d, d, 1)

    def forward(self, v):                               # v: [B, d, N]
        F = torch.fft.rfft(v, dim=-1)
        m = min(self.modos, F.shape[-1])
        out = torch.zeros_like(F)
        out[..., :m] = torch.einsum("bim,iom->bom", F[..., :m], self.w[..., :m])
        return torch.fft.irfft(out, n=v.shape[-1], dim=-1) + self.local(v)


class FNO1d(Operador):
    nombre = "fno"

    def __init__(self, dominio, d: int = 32, modos: int = 12, capas: int = 4):
        super().__init__(dominio)
        if not getattr(dominio, "malla_regular", False):
            raise ValueError(f"FNO exige una malla 1D uniforme; el dominio '{dominio.name}' es una nube de puntos")
        self.lift = nn.Linear(dominio.d_point + dominio.d_cond, d)
        self.capas = nn.ModuleList(_CapaFourier(d, modos) for _ in range(capas))
        self.f = _mlp(d, 2 * d, dominio.n_fields, capas=1)
        self.s = _mlp(d + dominio.d_cond, 2 * d, dominio.n_scalars)

    def operador(self, b):
        v = self.lift(self.entrada(b)).transpose(1, 2)
        for i, c in enumerate(self.capas):
            v = c(v)
            if i < len(self.capas) - 1:
                v = torch.nn.functional.gelu(v)
        v = v.transpose(1, 2)
        self._rasgos = (v, v.mean(1))
        return self.f(v), self.s(torch.cat([v.mean(1), b["cond"]], -1))


class DeepONet(Operador):
    """Rama: la función de entrada. En malla regular son los tokens en orden (sensores fijos) más las
    condiciones; en una nube de puntos (sangre) las posiciones no son la entrada del operador y la rama
    recibe solo las condiciones. Tronco: el token de consulta. Salida: Σ_k rama_k · tronco_k por campo."""
    nombre = "deeponet"

    def __init__(self, dominio, d: int = 96, p: int = 48, n_sensores: int | None = None):
        super().__init__(dominio)
        self.p, self.nf = p, max(dominio.n_fields, 1)
        self.malla = bool(getattr(dominio, "malla_regular", False))
        self.n_sensores = n_sensores
        self.rama = None if self.malla else _mlp(dominio.d_cond, d, p * self.nf)       # con malla: al ver N
        self.tronco = _mlp(dominio.d_point, d, p * self.nf)
        self.sesgo = nn.Parameter(torch.zeros(self.nf))
        self.s = _mlp(p * self.nf + dominio.d_cond, d, dominio.n_scalars)
        self._d = d

    def construir_rama(self, n_tokens):
        """Con malla, la rama depende del número de sensores: se crea al conocer la resolución."""
        if self.rama is None:
            self.n_sensores = n_tokens
            self.rama = _mlp(n_tokens * self.dominio.d_point + self.dominio.d_cond, self._d,
                             self.p * self.nf).to(self.sesgo.device)
        return self

    def operador(self, b):
        pts, cond = b["points"], b["cond"]
        B, N, _ = pts.shape
        if self.malla:
            self.construir_rama(N)
            if N != self.n_sensores:
                raise ValueError(f"DeepONet: la rama se entrenó con {self.n_sensores} sensores y llegan {N}")
            r = self.rama(torch.cat([pts.reshape(B, -1), cond], -1))
        else:
            r = self.rama(cond)
        t = self.tronco(pts).view(B, N, self.nf, self.p)
        self._rasgos = (torch.cat([t.reshape(B, N, -1), r.unsqueeze(1).expand(B, N, -1)], -1), r)
        f = torch.einsum("bfp,bnfp->bnf", r.view(B, self.nf, self.p), t) / self.p ** 0.5 + self.sesgo
        return f[..., :self.dominio.n_fields], self.s(torch.cat([r, cond], -1))


class _BloqueTransolver(nn.Module):
    def __init__(self, d, n_slices, n_heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.slicing = PhysicsSlicing(d, n_slices)
        self.att = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ff = _mlp(d, 2 * d, d, capas=1)

    def forward(self, h):
        z, w = self.slicing(self.n1(h))
        z = self.att(z, z, z, need_weights=False)[0]
        h = h + PhysicsSlicing.deslice(z, w)
        return h + self.ff(self.n2(h))


class Transolver(Operador):
    nombre = "transolver"

    def __init__(self, dominio, d: int = 48, n_slices: int = 12, capas: int = 3, n_heads: int = 4):
        super().__init__(dominio)
        self.enc = _mlp(dominio.d_point + dominio.d_cond, d, d, capas=1)
        self.bloques = nn.ModuleList(_BloqueTransolver(d, n_slices, n_heads) for _ in range(capas))
        self.norm = nn.LayerNorm(d)
        self.f = _mlp(d, 2 * d, dominio.n_fields, capas=1)
        self.s = _mlp(d + dominio.d_cond, 2 * d, dominio.n_scalars)

    def operador(self, b):
        h = self.enc(self.entrada(b))
        for bl in self.bloques:
            h = bl(h)
        h = self.norm(h)
        self._rasgos = (h, h.mean(1))
        return self.f(h), self.s(torch.cat([h.mean(1), b["cond"]], -1))


OPERADORES = {"mlp_por_punto": PointMLP, "fno": FNO1d, "deeponet": DeepONet, "transolver": Transolver}


def crear_operador(nombre: str, dominio, ejemplo: dict | None = None, **kw):
    """Crea una línea base. `ejemplo` (un lote cualquiera) fija lo que depende de la resolución (la rama
    de DeepONet) ANTES de crear el optimizador. Lanza ValueError si la arquitectura no aplica al dominio."""
    if nombre not in OPERADORES:
        raise KeyError(f"operador '{nombre}' desconocido; disponibles: {sorted(OPERADORES)}")
    m = OPERADORES[nombre](dominio, **kw)
    if isinstance(m, DeepONet) and m.malla:
        if ejemplo is None:
            raise ValueError("DeepONet en malla regular necesita `ejemplo` para fijar el número de sensores")
        m.construir_rama(ejemplo["points"].shape[1])
    return m


def n_parametros(m) -> int:
    return sum(p.numel() for p in m.parameters())


def fit_operador(model, train, epochs=20, lr=2e-3, episodes_per_batch=4, schedule="constante", log=None):
    """Mismo optimizador, lotes, recorte de gradiente y pérdida que `fit_central` (sin memoria ni ecología)."""
    log = log if log is not None else {}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05) \
        if schedule == "coseno" else None
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for b in episode_batches(train, episodes_per_batch):
            b = to_device(b, model.device)
            out = model(b)
            loss = sample_losses(out["fields"], out["scalars"], b).mean()
            if not torch.isfinite(loss):
                log["lotes_no_finitos"] = log.get("lotes_no_finitos", 0) + 1
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * b["points"].shape[0]
            n += b["points"].shape[0]
        if sched is not None:
            sched.step()
        log.setdefault("perdida", []).append(tot / max(n, 1))
    log["segundos"] = time.perf_counter() - t0
    model.eval()
    return log
