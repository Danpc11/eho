"""Experiment H (v0.5): active learning loop decided by the colony.

Each round there are 30 candidate episodes (24 known + 6 new: POLYCYTHEMIA, hematocrit 0.55-0.70,
in blood; high-frequency initial conditions in advection-diffusion).
v0.5: all agents with plasmodial memory (which merges when full) and fitting with an anchor
λ Σ (w - w0)² plus replay of 60 episodes to forget less of the known. Budget: up to 4 simulations
per round, 3 rounds. After simulating, each agent is retrained on its new data (with its own
simulator) plus replay of the previous data, and consolidates its memory.

Strategies:
  random      4 random candidates
  average     the 4 with the highest mean novelty value
  colony      the colony chooses one by one (absolute value) and CAN STOP if nothing is worth it
Metric: agent error (k = 2 context examples) on known and new test sets, per round.
Usage: python experiments/exp_active_colony.py <blood|advdiff1d> <seed> [base_epochs]
"""
import copy, json, sys
import torch

sys.path.insert(0, ".")
from eho import default_device
from eho.domains import Blood, AdvectionDiffusion1D, concat, subset
from eho.hive import build_hive
from eho.active import NoveltyValue
from eho.colony import BeeColony, colony_select
from eho.train_central import fit_central, evaluate_fewshot

ROUNDS, BUDGET, N_KNOWN, N_NEW = 3, 4, 24, 6


def make_domain(name):
    if name == "blood":
        sims = [Blood(simulator="quemada"), Blood(simulator="carreau")]
        known = lambda sim: Blood(simulator=sim)
        new = lambda sim: Blood(simulator=sim, H_range=(0.55, 0.70))      # polycythemia
        regs, test_reg, dv = ["healthy", "t2d"], "prediabetes", 2
        test_sim = "real"
    else:
        sims = [AdvectionDiffusion1D()]
        known = lambda sim: AdvectionDiffusion1D()
        new = lambda sim: AdvectionDiffusion1D(k_min=4)
        regs, test_reg, dv = ["diffusive", "advective"], None, 5
        test_sim = None
    return sims, known, new, regs, test_reg, dv, test_sim


def candidate_pool(known, new, regs, r, seed, sim):
    """30 candidate episodes: the first N_KNOWN known and the last N_NEW new.
    With the same seed, all simulators see exactly the same conditions."""
    parts = []
    for i in range(N_KNOWN):
        parts.append(known(sim).generate(1, 8, regs[i % 2], 100000 * seed + 1000 * r + i))
    for i in range(N_NEW):
        parts.append(new(sim).generate(1, 8, regs[i % 2], 100000 * seed + 1000 * r + 500 + i))
    return concat(*parts)


if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    dev = default_device()
    sims, known, new, regs, test_reg, dv, test_sim = make_domain(name)
    simname = lambda d: getattr(d, "simulator", None)
    trains = [concat(*[s.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(regs)]) for s in sims]
    vsim = test_sim or simname(sims[0])
    val = concat(*[known(vsim).generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(regs)])
    treg = lambda i: test_reg or regs[i % 2]
    test_known = concat(*[known(vsim).generate(1, 10, treg(i), 7000 + i) for i in range(16)])
    test_new = concat(*[new(vsim).generate(1, 10, treg(i), 7500 + i) for i in range(16)])

    base = build_hive(sims, trains, val, n_agents=4, diverse=True, epochs=epochs, d_val=dv, seed=seed, device=dev)
    sim_of = [simname(sims[a % len(sims)]) for a in range(4)]

    def evaluate(agents):
        ek = [evaluate_fewshot(m, test_known, 2) for m in agents]
        en = [evaluate_fewshot(m, test_new, 2) for m in agents]
        f = lambda L, k: sum(x[k] for x in L) / len(L)
        return {"known_scalars": f(ek, "scalars_MAE"), "known_fields": f(ek, "fields_L2rel"),
                "new_scalars": f(en, "scalars_MAE"), "new_fields": f(en, "fields_L2rel")}

    res = {"domain": name, "seed": seed, "initial": evaluate(base), "strategies": {}}
    print("initial", res["initial"], flush=True)
    for strat in ["random", "average", "colony", "average_no_anchor"]:
        agents = copy.deepcopy(base)
        anchor = 0.0 if strat == "average_no_anchor" else 1e-2
        n_rep = 30 if strat == "average_no_anchor" else 60
        new_data = [[] for _ in agents]
        hist = []
        gen = torch.Generator().manual_seed(seed)
        for r in range(ROUNDS):
            pool = candidate_pool(known, new, regs, r, seed, sim_of[0])
            nv = NoveltyValue(agents).fit(val)
            V, eps = nv.episode_values(pool)                                    # [A, 30]
            if strat == "random":
                chosen = torch.randperm(V.shape[1], generator=gen)[:BUDGET].tolist()
            elif strat.startswith("average"):
                chosen = V.mean(0).topk(BUDGET).indices.tolist()
            else:
                chosen, remaining = [], list(range(V.shape[1]))
                for t in range(BUDGET):
                    c, _ = colony_select(V[:, remaining], BeeColony(quorum=0.5, sigma=4.0, t_max=60.0, noise=0.05,
                                                                  seed=100 * r + t), normalize=False)
                    if c is None:
                        break                                                      # nothing is worth it
                    chosen.append(remaining.pop(c))
            n_new = sum(1 for c in chosen if c >= N_KNOWN)
            # simulate what was chosen: each agent with ITS simulator
            for a, m in enumerate(agents):
                pool_a = candidate_pool(known, new, regs, r, seed, sim_of[a])
                for c in chosen:
                    new_data[a].append(subset(pool_a, torch.nonzero(pool_a["episode"] == eps[c]).flatten()))
                if new_data[a]:
                    nd = concat(*new_data[a])
                    all_eps = trains[a % len(trains)]["episode"].unique()
                    rep_eps = all_eps[torch.randperm(all_eps.numel(), generator=torch.Generator().manual_seed(seed + a))[:n_rep]]
                    rep = subset(trains[a % len(trains)], torch.nonzero(torch.isin(trains[a % len(trains)]["episode"], rep_eps)).flatten())
                    fit_central(m, concat(rep, nd), val, epochs=6, lr=1e-3, eco_warmup=1000, anchor_lambda=anchor)
                    m.consolidate(nd)
                    m.eval()
            ev = evaluate(agents)
            ev.update({"round_no": r, "simulations": len(chosen), "chosen_new": n_new})
            hist.append(ev)
            print(strat, ev, flush=True)
        res["strategies"][strat] = hist
    json.dump(res, open(f"results/active_colony_{name}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
