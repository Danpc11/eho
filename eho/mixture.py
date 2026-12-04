"""Fast-slow arbiter (v0.8): combine memory and fine-tuning by inverse precision.

Complementary learning systems (McClelland et al. 1995; Kumaran, Hassabis and McClelland 2016):
the hippocampus learns fast from few episodes and the neocortex extracts slow structure. The brain
arbitrates between systems according to their uncertainty (Daw, Niv and Dayan, Nat. Neurosci. 2005).

In the EHO, memory wins with k ≤ 2 examples and fine-tuning with k = 5 (v0.3). Instead of choosing one,
they are combined with minimum-variance weights, estimated per k and per output on VALIDATION episodes:
        α_k = v_finetune(k) / (v_memory(k) + v_finetune(k)),     ŷ = α_k ŷ_memory + (1 - α_k) ŷ_finetune
If the errors of both were independent, the combination would have minimum variance; in practice
it should lie on the lower envelope of the two error-vs-k curves (test: exp_few_shot).
"""
import torch

from .domains.base import subset, split_episodes
from .model import sample_losses
from . import to_device


@torch.no_grad()
def memory_predictions(model, ds, k, seed=0):
    ctx, qry = split_episodes(ds, k, seed)
    model.eval()
    S, F, Y, T = [], [], [], []
    for e in ds["episode"].unique():
        q, c = qry[ds["episode"][qry] == e], ctx[ds["episode"][ctx] == e]
        out = model(subset(ds, q), context=subset(ds, c) if (k > 0 and model.memory is not None) else None)
        S.append(out["scalars"].cpu()); F.append(out["fields"].cpu())
        Y.append(ds["scalars"][q]); T.append(ds["fields"][q])
    return torch.cat(S), torch.cat(F), torch.cat(Y), torch.cat(T)


def finetune_predictions(factory, state, ds, k, steps=30, lr=1e-3, mode="everything", seed=0):
    ctx, qry = split_episodes(ds, k, seed)
    S, F = [], []
    for e in ds["episode"].unique():
        q, c = qry[ds["episode"][qry] == e], ctx[ds["episode"][ctx] == e]
        m = _copy(factory, state)
        if k > 0 and steps > 0:
            opt = torch.optim.Adam(m.moe.parameters() if mode == "head" else m.parameters(), lr=lr)
            cb = to_device(subset(ds, c), m.device)
            m.train()
            for _ in range(steps):
                o = m(cb)
                loss = sample_losses(o["fields"], o["scalars"], cb).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            o = m(subset(ds, q))
        S.append(o["scalars"].cpu()); F.append(o["fields"].cpu())
    return torch.cat(S), torch.cat(F)


class FastSlowArbiter:
    def fit(self, mem_val, ft_val):
        """mem_val, ft_val: (scalars, fields, y, target_fields) on validation for the same k."""
        Sm, Fm, Y, T = mem_val
        Sf, Ff = ft_val[:2]
        vm, vf = ((Sm - Y) ** 2).mean(0), ((Sf - Y) ** 2).mean(0)
        self.a_s = vf / (vm + vf).clamp(min=1e-12)                       # per scalar output
        wm, wf = ((Fm - T) ** 2).mean(), ((Ff - T) ** 2).mean()
        self.a_f = float(wf / (wm + wf).clamp(min=1e-12)) if T.numel() else 0.5
        return self

    def combine(self, mem, ft):
        Sm, Fm = mem[:2]
        Sf, Ff = ft[:2]
        return self.a_s * Sm + (1 - self.a_s) * Sf, self.a_f * Fm + (1 - self.a_f) * Ff


class MultiArbiter:
    """Arbiter among N predictors (v0.9): weights proportional to the precision (1 / mean squared error
    on validation), per scalar output and for the fields. Generalizes the fast-slow arbiter: it also
    arbitrates between memories (on advection-diffusion the episodic one alone beats the full one)."""

    def fit(self, preds_val, Y, T):
        """preds_val: list of (scalars, fields) on validation."""
        inv_s = torch.stack([1.0 / ((S - Y) ** 2).mean(0).clamp(min=1e-12) for S, _ in [p[:2] for p in preds_val]])
        self.w_s = inv_s / inv_s.sum(0, keepdim=True)                       # [N, D]
        if T.numel():
            inv_f = torch.stack([1.0 / ((F - T) ** 2).mean().clamp(min=1e-12) for _, F in [p[:2] for p in preds_val]])
            self.w_f = inv_f / inv_f.sum()
        else:
            self.w_f = torch.full((len(preds_val),), 1.0 / len(preds_val))
        return self

    def combine(self, preds):
        S = sum(w * p[0] for w, p in zip(self.w_s, preds))
        F = sum(float(w) * p[1] for w, p in zip(self.w_f, preds))
        return S, F


def errors(S, F, Y, T):
    out = {"scalars_MAE": float((S - Y).abs().mean())}
    if T.numel():
        rel = torch.linalg.vector_norm(F - T, dim=(1, 2)) / torch.linalg.vector_norm(T, dim=(1, 2)).clamp(min=1e-6)
        out["fields_L2rel"] = float(rel.mean())
    return out


def _copy(factory, state):
    """Copy of the base model. If `state` is the model itself, it is copied whole: its memories have
    variable-size buffers (nodes, novelty map) that load_state_dict cannot load into a
    newly created model (bug of v0.7 in fine-tuning)."""
    import copy
    if isinstance(state, torch.nn.Module):
        return copy.deepcopy(state)
    from .train_central import load_flexible
    return load_flexible(factory(), state)
