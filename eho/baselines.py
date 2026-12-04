"""Baselines of the paper (v0.7), with the SAME budget and the same data as the EHO.

Three families, one per claim:

1. Label-free novelty (claim 2). Detectors with a "higher = newer" score:
       inputs        Mahalanobis and kNN on the raw inputs (conditions + token summary).
                     If these already detect what is new, the shift is visible and no memory is needed.
       features      Mahalanobis and kNN on the global state of the model (pooled).
       key           cosine kNN and Mahalanobis in the key space of the plasmodial memory:
                     the SAME space as the memory. Separates the effect of the space from the effect of the
                     mechanism (the v0.4 comparison mixed them).
       plasmodial    cosine novelty (v0.6) and by Kirchhoff effective resistance (v0.7).
       ensemble      variance of the predictions across agents (deep ensemble).
       inspection    error when predicting the labeled context (uses labels; reported separately).
2. What to simulate (claim 3): random, greedy novelty, greedy value (the same signal as
   the colony, without the bee dynamics), ensemble variance (approximation of BALD for
   regression with a Gaussian ensemble: same ordering as the epistemic variance) and core-set
   (k-centers in the key space).
3. Few-shot (claim 1): fine-tuning of the whole model or only of the expert head,
   with steps and rate chosen on validation episodes, and with its cost measured in seconds.
   The attentive neural process corresponds to the memory="episodic" variant of the same core.

Pending (not implemented): MC dropout (the core has no dropout) and MAML.
"""
from __future__ import annotations

import copy
import time

import torch
import torch.nn.functional as F

from .domains.base import subset, split_episodes
from .model import sample_losses
from . import to_device


# --------------------------------------------------------------------------------------------- metrics
def auroc(score_known: torch.Tensor, score_new: torch.Tensor) -> float:
    """AUROC = P(score of a new case > that of a known one); ties count 1/2."""
    a, b = score_known.double().flatten(), score_new.double().flatten()
    if a.numel() == 0 or b.numel() == 0:
        return float("nan")
    gt = (b.unsqueeze(1) > a.unsqueeze(0)).double().mean()
    eq = (b.unsqueeze(1) == a.unsqueeze(0)).double().mean()
    return float(gt + 0.5 * eq)


def auroc_ic(score_known, score_new, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """AUROC with a percentile bootstrap interval (independent resampling of both groups)."""
    g = torch.Generator().manual_seed(seed)
    a, b = score_known.flatten(), score_new.flatten()
    vals = []
    for _ in range(n_boot):
        ia = torch.randint(a.numel(), (a.numel(),), generator=g)
        ib = torch.randint(b.numel(), (b.numel(),), generator=g)
        vals.append(auroc(a[ia], b[ib]))
    v = torch.tensor(vals)
    lo, hi = v.quantile((1 - level) / 2), v.quantile(1 - (1 - level) / 2)
    return auroc(a, b), float(lo), float(hi)


# --------------------------------------------------------------------------------------------- novelty
def raw_inputs(ds) -> torch.Tensor:
    """Raw inputs: visible conditions + mean and SD of each token feature."""
    pts = ds["points"].float()
    return torch.cat([ds["cond"].float(), pts.mean(1), pts.std(1)], -1)


class Mahalanobis:
    """Mahalanobis distance with shrunk covariance (simple Ledoit-Wolf, fixed shrinkage)."""

    def __init__(self, shrink: float = 0.1):
        self.shrink = shrink

    def fit(self, X):
        X = X.double()
        self.mu = X.mean(0)
        C = torch.cov((X - self.mu).T).reshape(X.shape[1], X.shape[1])
        tr = torch.trace(C) / C.shape[0]
        C = (1 - self.shrink) * C + self.shrink * tr * torch.eye(C.shape[0], dtype=C.dtype)
        self.P = torch.linalg.inv(C + 1e-9 * torch.eye(C.shape[0], dtype=C.dtype))
        return self

    def score(self, X):
        d = X.double() - self.mu
        return ((d @ self.P) * d).sum(-1).clamp(min=0).sqrt().float()


def knn_score(R: torch.Tensor, X: torch.Tensor, k: int = 5, metric: str = "euclidean") -> torch.Tensor:
    """Mean distance to the k nearest neighbors in the reference R."""
    if metric == "cosine":
        D = 1.0 - F.normalize(X, dim=-1) @ F.normalize(R, dim=-1).T
    else:
        mu, sd = R.mean(0), R.std(0) + 1e-6
        D = torch.cdist((X - mu) / sd, (R - mu) / sd)
    return D.topk(min(k, R.shape[0]), largest=False).values.mean(-1)


@torch.no_grad()
def _reps(agent, ds, chunk: int = 256):
    out = {}
    for i in range(0, ds["episode"].numel(), chunk):
        r = agent.representations(subset(ds, torch.arange(i, min(i + chunk, ds["episode"].numel()))))
        for k, v in r.items():
            out.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def ensemble_variance(agents, ds, scale=None) -> torch.Tensor:
    """Variance across agents of the scalar predictions (without context), averaged over dimensions."""
    P = torch.stack([a(ds)["scalars"].cpu() for a in agents])                 # [A,B,D]
    if scale is not None:
        P = P / scale
    return P.var(0).mean(-1)


@torch.no_grad()
def novelty_detectors(agents, reference, ds, k: int = 5) -> dict[str, torch.Tensor]:
    """All label-free novelty scores for `ds` (higher = newer).

    The per-agent detectors are standardized with their distribution on `reference` and averaged
    across agents, the same as the colony averages its values."""
    out = {}
    Xr, Xd = raw_inputs(reference), raw_inputs(ds)
    out["mahalanobis_inputs"] = Mahalanobis().fit(Xr).score(Xd)
    out["knn_inputs"] = knn_score(Xr, Xd, k)
    per = {}

    def add(name, s_ref, s_ds):
        mu, sd = s_ref.mean(), s_ref.std().clamp(min=1e-8)
        per.setdefault(name, []).append((s_ds - mu) / sd)

    for a in agents:
        Rr, Rd = _reps(a, reference), _reps(a, ds)
        mp = Mahalanobis().fit(Rr["pooled"])
        add("features_mahalanobis", mp.score(Rr["pooled"]), mp.score(Rd["pooled"]))
        add("features_knn", _loo_knn(Rr["pooled"], k), knn_score(Rr["pooled"], Rd["pooled"], k))
        if "key" in Rr:
            add("key_knn_cosine", _loo_knn(Rr["key"], 1, "cosine"), knn_score(Rr["key"], Rd["key"], 1, "cosine"))
            m = Mahalanobis().fit(Rr["key"])
            add("key_mahalanobis", m.score(Rr["key"]), m.score(Rd["key"]))
        if a.memory is not None and a.memory.mpc is not None and len(a.memory.mpc) > 1:
            for mode in ("cosine", "resistance", "energy"):
                add(f"plasmodial_{mode}", a.novelty(reference, mode).cpu(), a.novelty(ds, mode).cpu())
    out.update({k: torch.stack(v).mean(0) for k, v in per.items()})
    out["ensemble_variance"] = ensemble_variance(agents, ds)
    return out


def _loo_knn(R, k, metric="euclidean"):
    """kNN of the reference against itself, excluding the point itself (to standardize)."""
    if metric == "cosine":
        D = 1.0 - F.normalize(R, dim=-1) @ F.normalize(R, dim=-1).T
    else:
        mu, sd = R.mean(0), R.std(0) + 1e-6
        D = torch.cdist((R - mu) / sd, (R - mu) / sd)
    D.fill_diagonal_(float("inf"))
    return D.topk(min(k, R.shape[0] - 1), largest=False).values.mean(-1)


def episode_mean(score: torch.Tensor, episode: torch.Tensor):
    eps = episode.unique()
    return torch.stack([score[episode == e].mean() for e in eps]), eps


# --------------------------------------------------------------------------------------------- what to simulate
@torch.no_grad()
def select(strategy: str, twin, candidates, budget: int, gen: torch.Generator | None = None,
           reference=None) -> list[int]:
    """Episodes chosen by a baseline strategy (it always spends the full budget,
    except "colony", which can choose fewer). Returns episode ids of `candidates`."""
    eps = candidates["episode"].unique()
    if strategy == "random":
        return eps[torch.randperm(eps.numel(), generator=gen)[:budget]].tolist()
    if strategy == "colony":
        return [e["episode"] for e in twin.propose(candidates)]
    if strategy in ("greedy_novelty", "greedy_value"):
        V, veps, parts = twin.value.episode_values(candidates)
        v = parts["novelty"] if strategy == "greedy_novelty" else V
        return veps[v.mean(0).topk(min(budget, veps.numel())).indices].tolist()
    if strategy == "variance":
        s, veps = episode_mean(ensemble_variance(twin.agents, candidates, twin.scale), candidates["episode"])
        return veps[s.topk(min(budget, veps.numel())).indices].tolist()
    if strategy == "coreset":
        if reference is None:
            # what is already known: validation + what agent 0 already incorporated
            from .domains.base import concat
            prev = getattr(twin, "_accumulated", [[]])[0]
            reference = concat(twin.validation, *prev) if prev else twin.validation
            reference = {k: v for k, v in reference.items() if k in candidates}
        return _coreset(twin.agents[0], reference, candidates, budget)
    raise ValueError(f"unknown strategy: {strategy}")


@torch.no_grad()
def _coreset(agent, reference, candidates, budget):
    """Greedy k-centers (Sener and Savarese, ICLR 2018) in the key space, per episode."""
    space = "key" if agent.memory is not None else "pooled"
    R = _reps(agent, reference)[space]
    C = _reps(agent, candidates)[space]
    eps = candidates["episode"].unique()
    Ce = torch.stack([C[candidates["episode"] == e].mean(0) for e in eps])
    dmin = torch.cdist(Ce, R).min(1).values
    chosen = []
    for _ in range(min(budget, eps.numel())):
        j = int(dmin.argmax())
        chosen.append(int(eps[j]))
        dmin = torch.minimum(dmin, torch.cdist(Ce, Ce[j:j + 1]).squeeze(-1))
        dmin[j] = -1.0
    return chosen


# --------------------------------------------------------------------------------------------- few-shot
def finetune_fewshot(model_factory, state, ds, k_context, steps=30, lr=1e-3, mode="everything", seed=0):
    """Fine-tuning per episode with its k examples. mode: "everything" | "head" (only the experts).
    Returns mean errors and seconds per episode (adaptation cost)."""
    ctx_idx, qry_idx = split_episodes(ds, k_context, seed)
    errs = {"fields_L2rel": 0.0, "scalars_MAE": 0.0}
    n, secs, n_ep = 0, 0.0, 0
    for e in ds["episode"].unique():
        m = _copy(model_factory, state)
        q = qry_idx[ds["episode"][qry_idx] == e]
        c = ctx_idx[ds["episode"][ctx_idx] == e]
        t0 = time.perf_counter()
        if k_context > 0 and steps > 0:
            params = m.moe.parameters() if mode == "head" else m.parameters()
            opt = torch.optim.Adam(params, lr=lr)
            cb = to_device(subset(ds, c), m.device)
            m.train()
            for _ in range(steps):
                out = m(cb)
                loss = sample_losses(out["fields"], out["scalars"], cb).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        secs += time.perf_counter() - t0
        n_ep += 1
        m.eval()
        with torch.no_grad():
            qb = to_device(subset(ds, q), m.device)
            out = m(qb)
            t = qb["fields"]
            if t.numel():
                rel = torch.linalg.vector_norm(out["fields"] - t, dim=(1, 2)) / \
                    torch.linalg.vector_norm(t, dim=(1, 2)).clamp(min=1e-6)
                errs["fields_L2rel"] += float(rel.sum())
            errs["scalars_MAE"] += float((out["scalars"] - qb["scalars"]).abs().mean(-1).sum())
        n += q.numel()
    res = {k: v / max(n, 1) for k, v in errs.items()}
    res["seconds_per_episode"] = secs / max(n_ep, 1)
    return res


def tuned_finetune(model_factory, state, val, test, k_context, grid=None, seed=0):
    """Fine-tuning with hyperparameters chosen on validation (so that the baseline is fair)."""
    grid = grid or [dict(steps=s, lr=lr, mode=m) for s in (10, 30, 100) for lr in (3e-4, 1e-3, 3e-3)
                    for m in ("everything", "head")]
    best, best_err = None, float("inf")
    for h in grid:
        r = finetune_fewshot(model_factory, state, val, k_context, seed=seed, **h)
        e = r["scalars_MAE"] + r["fields_L2rel"]
        if e < best_err:
            best, best_err = h, e
    r = finetune_fewshot(model_factory, state, test, k_context, seed=seed, **best)
    r["hyperparameters"] = best
    return r


@torch.no_grad()
def memory_adaptation_cost(model, ds, k_context, seed=0):
    """Seconds per episode of adaptation by memory (only reading the context)."""
    ctx_idx, qry_idx = split_episodes(ds, k_context, seed)
    model.eval()
    t0, n = time.perf_counter(), 0
    for e in ds["episode"].unique():
        q = qry_idx[ds["episode"][qry_idx] == e]
        c = ctx_idx[ds["episode"][ctx_idx] == e]
        model(subset(ds, q), context=subset(ds, c) if k_context > 0 else None)
        n += 1
    return (time.perf_counter() - t0) / max(n, 1)


def _copy(factory, state):
    """Copy of the base model. If `state` is the model itself, it is copied whole: its memories have
    variable-size buffers (nodes, novelty map) that load_state_dict cannot load into a
    newly created model (bug of v0.7 in fine-tuning)."""
    import copy
    if isinstance(state, torch.nn.Module):
        return copy.deepcopy(state)
    from .train_central import load_flexible
    return load_flexible(factory(), state)
