"""Operator baselines (v0.10.2): FNO, DeepONet, Transolver and per-point MLP.

All of them use the EHO data interface (eho/domains/base.py) and return the same as the central
model, {"fields": [B, N, n_fields], "scalars": [B, n_scalars]}, so they are trained with the same
loss, evaluated with the same functions and fitted per patient with `baselines.finetune_fewshot`.

They are OUR OWN compact implementations of each architecture, of the size of the EHO (tens of thousands of
parameters), not the official codes. They serve to know whether the EHO competes on equal data and
budget; for the paper the reference codes with their hyperparameters must be added.

    FNO1d       Li et al. 2021. Fourier layers over a uniform 1D mesh. Requires `domain.regular_mesh`.
    DeepONet    Lu et al. 2021. Branch (the input function) times trunk (the query coordinate).
    Transolver  Wu et al. 2024. Physics slicing + attention between slices, in several layers.
    PointMLP    Per-point MLP with a global summary: the floor of the comparison.

None has memory or reads context: with k measurements of the patient they can only adapt by fine-tuning.
"""
import time

import torch
import torch.nn as nn

from . import to_device
from .model import sample_losses
from .slicing import PhysicsSlicing
from .train_central import episode_batches
from ._compat import SpanishAliases


def _mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*mods, nn.Linear(d, o))


class Operator(SpanishAliases, nn.Module):
    """Common base: moves the batch to the device, joins points and conditions, and applies the domain
    constraints to the scalars (the same as the EHO)."""
    name = "operator"

    def __init__(self, domain):
        super().__init__()
        self.domain = domain
        self.memory = None                       # for the evaluation functions shared with the EHO

    @property
    def device(self):
        return next(self.parameters()).device

    def entry(self, batch):
        pts, cond = batch["points"], batch["cond"]
        return torch.cat([pts, cond.unsqueeze(1).expand(pts.shape[0], pts.shape[1], -1)], -1)

    def forward(self, batch, context=None, **_):
        batch = to_device(batch, self.device)
        fields, scal = self.operator(batch)
        self._features = tuple(t.detach() for t in self._features)     # no graph: the model must be copyable
        return {"fields": fields, "scalars": self.domain.postprocess(scal)}

    @torch.no_grad()
    def representations(self, batch):
        """Internal features, like EHOCentral.representations: "pooled" [B, d] (global summary) and "tokens"
        [B, N, d'] (per point). They are used by the Bayesian memory, which this way sits on top of any operator."""
        self(batch)
        tok, pooled = self._features
        return {"pooled": pooled, "tokens": tok}


class PointMLP(Operator):
    name = "mlp_per_point"

    def __init__(self, domain, d: int = 128):
        super().__init__(domain)
        i = domain.d_point + domain.d_cond
        self.enc = _mlp(i, d, d)
        self.f = _mlp(2 * d, d, domain.n_fields)
        self.s = _mlp(d + domain.d_cond, d, domain.n_scalars)

    def operator(self, b):
        h = self.enc(self.entry(b))
        g = h.mean(1)
        self._features = (h, g)
        return self.f(torch.cat([h, g.unsqueeze(1).expand_as(h)], -1)), self.s(torch.cat([g, b["cond"]], -1))


class _FourierLayer(nn.Module):
    def __init__(self, d, modes):
        super().__init__()
        self.modes = modes
        self.w = nn.Parameter(torch.randn(d, d, modes, dtype=torch.cfloat) / d)
        self.local = nn.Conv1d(d, d, 1)

    def forward(self, v):                               # v: [B, d, N]
        F = torch.fft.rfft(v, dim=-1)
        m = min(self.modes, F.shape[-1])
        out = torch.zeros_like(F)
        out[..., :m] = torch.einsum("bim,iom->bom", F[..., :m], self.w[..., :m])
        return torch.fft.irfft(out, n=v.shape[-1], dim=-1) + self.local(v)


class FNO1d(Operator):
    name = "fno"

    def __init__(self, domain, d: int = 32, modes: int = 12, layers: int = 4):
        super().__init__(domain)
        if not getattr(domain, "regular_mesh", False):
            raise ValueError(f"FNO requires a uniform 1D mesh; domain '{domain.name}' is a point cloud")
        self.lift = nn.Linear(domain.d_point + domain.d_cond, d)
        self.layers = nn.ModuleList(_FourierLayer(d, modes) for _ in range(layers))
        self.f = _mlp(d, 2 * d, domain.n_fields, layers=1)
        self.s = _mlp(d + domain.d_cond, 2 * d, domain.n_scalars)

    def operator(self, b):
        v = self.lift(self.entry(b)).transpose(1, 2)
        for i, c in enumerate(self.layers):
            v = c(v)
            if i < len(self.layers) - 1:
                v = torch.nn.functional.gelu(v)
        v = v.transpose(1, 2)
        self._features = (v, v.mean(1))
        return self.f(v), self.s(torch.cat([v.mean(1), b["cond"]], -1))


class DeepONet(Operator):
    """Branch: the input function. On a regular mesh it is the tokens in order (fixed sensors) plus the
    conditions; on a point cloud (blood) the positions are not the operator input and the branch
    receives only the conditions. Trunk: the query token. Output: Σ_k branch_k · trunk_k per field."""
    name = "deeponet"

    def __init__(self, domain, d: int = 96, p: int = 48, n_sensors: int | None = None):
        super().__init__(domain)
        self.p, self.nf = p, max(domain.n_fields, 1)
        self.mesh = bool(getattr(domain, "regular_mesh", False))
        self.n_sensors = n_sensors
        self.branch = None if self.mesh else _mlp(domain.d_cond, d, p * self.nf)       # with mesh: on seeing N
        self.trunk = _mlp(domain.d_point, d, p * self.nf)
        self.bias = nn.Parameter(torch.zeros(self.nf))
        self.s = _mlp(p * self.nf + domain.d_cond, d, domain.n_scalars)
        self._d = d

    def build_branch(self, n_tokens):
        """With a mesh, the branch depends on the number of sensors: it is created once the resolution is known."""
        if self.branch is None:
            self.n_sensors = n_tokens
            self.branch = _mlp(n_tokens * self.domain.d_point + self.domain.d_cond, self._d,
                             self.p * self.nf).to(self.bias.device)
        return self

    def operator(self, b):
        pts, cond = b["points"], b["cond"]
        B, N, _ = pts.shape
        if self.mesh:
            self.build_branch(N)
            if N != self.n_sensors:
                raise ValueError(f"DeepONet: the branch was trained with {self.n_sensors} sensors and {N} arrived")
            r = self.branch(torch.cat([pts.reshape(B, -1), cond], -1))
        else:
            r = self.branch(cond)
        t = self.trunk(pts).view(B, N, self.nf, self.p)
        self._features = (torch.cat([t.reshape(B, N, -1), r.unsqueeze(1).expand(B, N, -1)], -1), r)
        f = torch.einsum("bfp,bnfp->bnf", r.view(B, self.nf, self.p), t) / self.p ** 0.5 + self.bias
        return f[..., :self.domain.n_fields], self.s(torch.cat([r, cond], -1))


class _TransolverBlock(nn.Module):
    def __init__(self, d, n_slices, n_heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.slicing = PhysicsSlicing(d, n_slices)
        self.att = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ff = _mlp(d, 2 * d, d, layers=1)

    def forward(self, h):
        z, w = self.slicing(self.n1(h))
        z = self.att(z, z, z, need_weights=False)[0]
        h = h + PhysicsSlicing.deslice(z, w)
        return h + self.ff(self.n2(h))


class Transolver(Operator):
    name = "transolver"

    def __init__(self, domain, d: int = 48, n_slices: int = 12, layers: int = 3, n_heads: int = 4):
        super().__init__(domain)
        self.enc = _mlp(domain.d_point + domain.d_cond, d, d, layers=1)
        self.blocks = nn.ModuleList(_TransolverBlock(d, n_slices, n_heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.f = _mlp(d, 2 * d, domain.n_fields, layers=1)
        self.s = _mlp(d + domain.d_cond, 2 * d, domain.n_scalars)

    def operator(self, b):
        h = self.enc(self.entry(b))
        for bl in self.blocks:
            h = bl(h)
        h = self.norm(h)
        self._features = (h, h.mean(1))
        return self.f(h), self.s(torch.cat([h.mean(1), b["cond"]], -1))


OPERATORS = {"mlp_per_point": PointMLP, "fno": FNO1d, "deeponet": DeepONet, "transolver": Transolver}


def create_operator(name: str, domain, example: dict | None = None, **kw):
    """Creates a baseline. `example` (any batch) fixes what depends on the resolution (the DeepONet
    branch) BEFORE creating the optimizer. Raises ValueError if the architecture does not apply to the domain."""
    if name not in OPERATORS:
        raise KeyError(f"unknown operator '{name}'; available: {sorted(OPERATORS)}")
    m = OPERATORS[name](domain, **kw)
    if isinstance(m, DeepONet) and m.mesh:
        if example is None:
            raise ValueError("DeepONet on a regular mesh needs `example` to fix the number of sensors")
        m.build_branch(example["points"].shape[1])
    return m


def n_parameters(m) -> int:
    return sum(p.numel() for p in m.parameters())


def fit_operator(model, train, epochs=20, lr=2e-3, episodes_per_batch=4, schedule="constant", log=None, val=None):
    """Same optimizer, batches, gradient clipping and loss as `fit_central` (without memory or ecology)."""
    log = log if log is not None else {}
    best, best_state = float("inf"), None          # v0.11.1: with val, keep the epoch with the lowest val loss
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05) \
        if schedule == "cosine" else None
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for b in episode_batches(train, episodes_per_batch):
            b = to_device(b, model.device)
            out = model(b)
            loss = sample_losses(out["fields"], out["scalars"], b).mean()
            if not torch.isfinite(loss):
                log["nonfinite_batches"] = log.get("nonfinite_batches", 0) + 1
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * b["points"].shape[0]
            n += b["points"].shape[0]
        if sched is not None:
            sched.step()
        log.setdefault("loss", []).append(tot / max(n, 1))
        if val is not None:
            v = operator_loss(model, val)
            log.setdefault("val_loss", []).append(v)
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
                log["best_epoch"] = len(log["loss"])
    if best_state is not None:
        model.load_state_dict(best_state)
    log["seconds"] = time.perf_counter() - t0
    model.eval()
    return log


@torch.no_grad()
def operator_loss(model, ds, episodes_per_batch=8) -> float:
    """Mean training loss of `model` on `ds` (no gradient), sample-weighted."""
    model.eval()
    tot, n = 0.0, 0
    for b in episode_batches(ds, episodes_per_batch, shuffle=False):
        b = to_device(b, model.device)
        out = model(b)
        loss = sample_losses(out["fields"], out["scalars"], b)
        tot += float(loss.sum())
        n += loss.numel()
    return tot / max(n, 1)
