"""Training of the central module with episodic memory (in-context learning).

Each batch contains several complete episodes; each sample reads from the others in its
episode. In this way the model learns to USE the memory to adapt with few examples.
The long-term memories are consolidated with the batches already seen (slow scale).
"""
import torch

from .model import sample_losses, load_balance_loss
from .domains.base import subset, split_episodes
from .train import ecology_epoch
from . import to_device


def episode_batches(ds, episodes_per_batch=4, shuffle=True, gen=None):
    eps = ds["episode"].unique()
    order = eps[torch.randperm(eps.numel(), generator=gen)] if shuffle else eps
    for i in range(0, order.numel(), episodes_per_batch):
        sel = torch.isin(ds["episode"], order[i:i + episodes_per_batch])
        yield subset(ds, torch.nonzero(sel).flatten())


def rebuild_memory(model, ds, passes: int = 2):
    """Rebuilds the plasmodial memory and the novelty map with the FINAL encoder (v0.7).

    During training the nodes are written with each epoch's encoder; at the end,
    many positions come from an encoder that no longer exists and novelty compares different spaces
    (AUROC of the plasmodial memory on blood: 0.64-0.74 vs 0.98 for a kNN with current keys).
    As in consolidation during sleep, past experience is replayed with the current model: the
    network and the map are emptied and all episodes are written again. The long-term neural memory is
    not touched: the model learned to read it during training."""
    model.eval()
    model.novelty_map.reset()
    if model.memory is not None and model.memory.mpc is not None:
        model.memory.mpc.reset()
        for _ in range(passes):                     # the 2nd pass adapts conductances and habituation
            for b in episode_batches(ds, 16, shuffle=False):
                b = to_device(b, model.device)
                with torch.no_grad():
                    _, pooled, _ = model.embed(b)
                    vals = model.domain.memory_values(b)
                    desc = model.memory.episode_descriptor(pooled, vals, b["episode"])
                    k = model.memory.key_proj(pooled)
                    model.memory.mpc.write(model.memory.long_key(k, desc), model.memory.standardize(vals),
                                           pos=model.memory.long_key(k, None))
    for b in episode_batches(ds, 16, shuffle=False):
        model.map_visit(b)


def fit_central(model, train, val, epochs=20, lr=2e-3, episodes_per_batch=4, eco_warmup=5,
                consolidate_every=1, verbose=False, log=None, anchor_lambda: float = 0.0,
                memory_from=None, rebuild: bool = True, succession: int = 0, schedule: str = "constant",
                evo=None, ecology_update: bool = True):
    """anchor_lambda > 0: penalizes moving away from the starting weights, λ Σ (w - w0)².
    Useful when fitting on new data so as not to forget what came before (L2-SP-type regularization).
    rebuild: at the end, rebuild the plasmodial memory and novelty map with the final encoder,
    from `memory_from` (default, `train`).
    succession: pioneer epochs (v0.8). During them Lotka-Volterra does not run and there are no extinctions: the
    abundances stay uniform while the experts' fitnesses are still noise. The ecology
    starts when there are real differences to select (ecological succession)."""
    log = log if log is not None else {}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05) \
        if schedule == "cosine" else None
    anchor = [p.detach().clone() for p in model.parameters()] if anchor_lambda > 0 else None
    use_epi = model.memory is not None
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for b in episode_batches(train, episodes_per_batch):
            b = to_device(b, model.device)
            out = model(b, episodic_self=use_epi)
            loss = sample_losses(out["fields"], out["scalars"], b).mean()
            if not model.use_ecology:
                loss = loss + 0.01 * load_balance_loss(out["pi"], model.moe.top_k)
            if anchor is not None:
                loss = loss + anchor_lambda * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), anchor))
            if not torch.isfinite(loss):
                log.setdefault("nonfinite_batches", 0)
                log["nonfinite_batches"] += 1
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * b["points"].shape[0]
            n += b["points"].shape[0]
            if use_epi and model.memory.ltm is not None and (ep + 1) % consolidate_every == 0 and ep >= eco_warmup:
                model.consolidate(b, pooled=out["pooled"].detach())
        if ep == epochs - 1:
            if rebuild:
                rebuild_memory(model, memory_from if memory_from is not None else train)
            else:
                for b in episode_batches(train, 16, shuffle=False):
                    model.map_visit(b)                              # "where I have been"
        # ecology_update=False (v0.9.4): do not touch abundances or extinctions (frozen ecology)
        if model.use_ecology and ep >= succession and ecology_update:
            # ecology statistics with in-context reading, as in real use
            # evo (v0.9.3): data for expert selection, distinct from validation; if
            # validation decides which experts live, it is no longer independent evidence
            ecology_epoch(_EpisodicView(model), evo if evo is not None else val, log,
                          allow_extinction=ep >= eco_warmup)
        if sched is not None:
            sched.step()
        log.setdefault("loss", []).append(tot / max(n, 1))
        if verbose:
            print(f"ep {ep:3d} | loss {tot / max(n, 1):.4f} | species {int(model.moe.active.sum())}", flush=True)
    return log


class _EpisodicView(torch.nn.Module):
    """Wraps the model so that ecology_epoch uses episodic reading."""

    def __init__(self, model):
        super().__init__()
        self.m = model
        self.moe, self.memory, self.use_memory = model.moe, None, False

    @property
    def device(self):
        return self.m.device

    def forward(self, batch, dense=False):
        return self.m(batch, dense=dense, episodic_self=self.m.memory is not None)

    def eval(self):
        self.m.eval()
        return self


@torch.no_grad()
def evaluate_fewshot(model, ds, k_context, seed=0):
    """Error on the query samples using k_context labeled examples from the SAME episode
    as context (no gradient). Returns a dict with the mean error per component."""
    model.eval()
    ctx_idx, qry_idx = split_episodes(ds, k_context, seed)
    errs = {"fields_L2rel": 0.0, "scalars_MAE": 0.0}
    n = 0
    for e in ds["episode"].unique():
        q = qry_idx[ds["episode"][qry_idx] == e]
        c = ctx_idx[ds["episode"][ctx_idx] == e]
        qb = subset(ds, q)
        out = model(qb, context=subset(ds, c) if (k_context > 0 and model.memory is not None) else None)
        f, t = out["fields"], to_device(qb, model.device)["fields"]
        rel = torch.linalg.vector_norm(f - t, dim=(1, 2)) / torch.linalg.vector_norm(t, dim=(1, 2)).clamp(min=1e-6)
        sc = (out["scalars"] - to_device(qb, model.device)["scalars"]).abs().mean(-1)
        errs["fields_L2rel"] += float(rel.sum())
        errs["scalars_MAE"] += float(sc.sum())
        n += q.numel()
    return {k: v / n for k, v in errs.items()}


VARIABLE_BUFFERS = ("novelty_map.", "memory.mpc.")     # the only buffers that can change size


def load_flexible(model, state):
    """Loads a state_dict skipping the variable-size buffers (memory nodes, novelty map),
    which a freshly created model has empty. Without this, load_state_dict fails (bug present since v0.4)."""
    own = model.state_dict()
    skipped = [k for k, v in state.items() if k not in own or own[k].shape != v.shape]
    bad = [k for k in skipped if not k.startswith(VARIABLE_BUFFERS)]
    if bad:                                          # v0.9.3: never silently discard trained weights
        raise RuntimeError(f"load_flexible: incompatible parameters that are not variable-size memories: {bad[:5]}")
    res = model.load_state_dict({k: v for k, v in state.items() if k not in skipped}, strict=False)
    # v0.9.4: the keys MISSING from the file are also checked; an absent parameter would keep
    # its random initialization without warning
    missing = [k for k in res.missing_keys if not k.startswith(VARIABLE_BUFFERS)]
    if missing:
        raise RuntimeError(f"load_flexible: parameters missing from the source state: {missing[:5]}")
    model.keys_omitted = skipped
    return model


def finetune_fewshot(model_factory, state, ds, k_context, steps=30, lr=1e-3, seed=0):
    """Gradient baseline: fine-tunes a copy of the model with the k examples of EACH episode
    and evaluates on its queries. It is expensive (one fit per episode), as in clinical practice."""
    ctx_idx, qry_idx = split_episodes(ds, k_context, seed)
    errs = {"fields_L2rel": 0.0, "scalars_MAE": 0.0}
    n = 0
    for e in ds["episode"].unique():
        m = model_factory()
        load_flexible(m, state)
        q = qry_idx[ds["episode"][qry_idx] == e]
        c = ctx_idx[ds["episode"][ctx_idx] == e]
        if k_context > 0:
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            cb = to_device(subset(ds, c), m.device)
            m.train()
            for _ in range(steps):
                out = m(cb)
                loss = sample_losses(out["fields"], out["scalars"], cb).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            qb = to_device(subset(ds, q), m.device)
            out = m(qb)
            rel = torch.linalg.vector_norm(out["fields"] - qb["fields"], dim=(1, 2)) / torch.linalg.vector_norm(qb["fields"], dim=(1, 2)).clamp(min=1e-6)
            sc = (out["scalars"] - qb["scalars"]).abs().mean(-1)
        errs["fields_L2rel"] += float(rel.sum())
        errs["scalars_MAE"] += float(sc.sum())
        n += q.numel()
    return {k: v / n for k, v in errs.items()}
