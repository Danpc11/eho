"""Building colonies: several DIVERSE central models + site inspection.

Without diversity, the agents are wrong together and agreement says nothing (groupthink,
observed in v0.2). Diversity is introduced along four axes:
    data         each agent sees a different subset of episodes (bootstrap 80 %)
    simulator    agents trained with different simulators (e.g. Mirheo vs HemoCell)
    architecture different number of slices and width
    memory       (v0.5) all with full memory: the plasmodial memory is the novelty signal
"""
import torch

from .central import EHOCentral
from .train_central import fit_central
from .domains.base import subset, split_episodes

ARCHS = [dict(n_slices=8, d=40), dict(n_slices=12, d=48), dict(n_slices=16, d=56), dict(n_slices=12, d=40)]
# v0.9.4: architecture diversity is an OFFSET from the base configuration
# (model.d, model.n_slices). With the default base (48, 12) it gives exactly ARCHS; with another base it
# respects it (before, ARCHS silently replaced what was configured).
ARCH_DELTAS = [dict(n_slices=-4, d=-8), dict(n_slices=0, d=0), dict(n_slices=4, d=8), dict(n_slices=0, d=-8)]


def diverse_archs(base_d: int, base_slices: int):
    return [dict(n_slices=max(2, base_slices + x["n_slices"]), d=max(8, base_d + x["d"])) for x in ARCH_DELTAS]
# v0.5: all with full memory. Agents without plasmodial memory gave a weak novelty
# signal and split the colony (2 against 2). Diversity remains in data,
# simulator and architecture.
MEMS = ["full", "full", "full", "full"]


def build_hive(domains, train_sets, val, n_agents=4, diverse=True, epochs=30, d_val=2, seed=0,
               device="cpu", bootstrap=0.8, archs=None, model_kwargs=None, fit_kwargs=None, verbose=False):
    """domains / train_sets: lists (one per simulator); agent a uses index a % len.

    diverse=False: all with the same simulator (the first), the same architecture and memory;
    only the seed changes (homogeneous colony, for comparison).
    """
    model_kwargs = dict(model_kwargs or {})
    explicit = archs is not None and len(archs) > 0
    if not explicit:
        archs = diverse_archs(model_kwargs.get("d", 48), model_kwargs.get("n_slices", 12)) if diverse else \
            [dict(d=model_kwargs.get("d", 48), n_slices=model_kwargs.get("n_slices", 12))]
    mem_default = model_kwargs.pop("memory", "full")
    fit_kwargs = {"eco_warmup": 5, **(fit_kwargs or {})}
    agents = []
    for a in range(n_agents):
        torch.manual_seed(1000 * seed + a)
        i = a % len(domains) if diverse else 0
        dom, full = domains[i], train_sets[i]
        eps = full["episode"].unique()
        keep = eps[torch.randperm(eps.numel())[: int(bootstrap * eps.numel())]] if diverse else eps
        tr = subset(full, torch.nonzero(torch.isin(full["episode"], keep)).flatten())
        arch = archs[a % len(archs)] if diverse else archs[min(1, len(archs) - 1) if explicit else 0]
        mem = mem_default
        kw = {**model_kwargs, **arch}
        m = EHOCentral(dom, memory=mem, d_val=d_val, **kw).to(device)
        fit_central(m, tr, val, epochs=epochs, **fit_kwargs)
        if verbose:
            print(f"  agent {a + 1}/{n_agents} ready ({getattr(dom, 'simulator', dom.name)}, {arch})", flush=True)
        m.eval()
        m.hive_info = {"simulator": getattr(dom, "simulator", dom.name), "memory": mem, **arch}
        m.init_kwargs = dict(memory=mem, d_val=d_val, **kw)       # v0.9.6: to rebuild it without pickle
        m.domain_index = i
        agents.append(m)
    return agents


@torch.no_grad()
def context_inspection(agents, ctx) -> torch.Tensor:
    """Inspection error per agent [A]: each context measurement is predicted with ALL the others
    (leave-one-out). v0.9.7: it is the ONLY implementation, used in calibration, evaluation and deployment
    (before, deployment used at most k_context auxiliary ones and calibration all of them: with 5 measurements
    the confidence signal was not the same as the certified one)."""
    n = int(ctx["episode"].numel())
    errs = []
    for m in agents:
        m.eval()
        err = 0.0
        for i in range(n):
            other = torch.cat([torch.arange(i), torch.arange(i + 1, n)])
            o = m(subset(ctx, torch.tensor([i])), context=subset(ctx, other) if other.numel() else None)["scalars"].cpu()
            err += float((o - ctx["scalars"][i:i + 1]).abs().mean())
        errs.append(err / max(n, 1))
    return torch.tensor(errs)


@torch.no_grad()
def predict_with_inspection(agents, ds, k=2, seed=0, return_episodes=False):
    """Query predictions P [A,Bq,D], targets Y [Bq,D] and inspection error CE [A,Bq]
    (and, with return_episodes, the episode of each query [Bq]).

    Site inspection: each agent predicts each context example using the OTHERS as
    context; its mean error indicates how well it knows this episode (patient, fluid).
    """
    ctx, qry = split_episodes(ds, k, seed)
    P, Y, CE, EP = [], [], [], []
    for e in ds["episode"].unique():
        q = qry[ds["episode"][qry] == e]
        c = ctx[ds["episode"][ctx] == e]
        if q.numel() == 0:
            continue
        P.append(torch.stack([m(subset(ds, q), context=subset(ds, c) if k > 0 else None)["scalars"].cpu()
                              for m in agents]))
        errs = context_inspection(agents, subset(ds, c)) if c.numel() else torch.zeros(len(agents))
        CE.append(errs.unsqueeze(-1).expand(-1, q.numel()))
        Y.append(ds["scalars"][q])
        EP.append(ds["episode"][q])
    out = (torch.cat(P, 1), torch.cat(Y), torch.cat(CE, 1))
    return out + (torch.cat(EP),) if return_episodes else out


@torch.no_grad()
def candidate_scores(agents, candidates, kappa: float = 1.0):
    """Value of simulating each candidate, per agent: novelty of its memory + disagreement with the colony.
    Returns [A, C]. The disagreement is the distance from the agent's prediction to the mean of the others."""
    nov = torch.stack([m.novelty(candidates).cpu() for m in agents])
    pred = torch.stack([m(candidates)["scalars"].cpu() for m in agents])          # [A,C,D]
    A = pred.shape[0]
    others = (pred.sum(0, keepdim=True) - pred) / max(A - 1, 1)
    dis = (pred - others).abs().mean(-1)
    z = lambda x: (x - x.mean()) / x.std().clamp(min=1e-6)
    return z(nov) + kappa * z(dis)
