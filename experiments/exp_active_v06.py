"""Experiment I (v0.6): when should the colony stop? Novelty alone vs novelty + inspection.

Same as experiment H (v0.5) but written with the Twin API (eho/twin.py), which is the
one that will be used with real data. Each round there are 30 candidate episodes (24 known + 6 new:
polycythemia in blood, high-frequency initial conditions in advection-diffusion); budget
of 4 simulations per round, 4 rounds.

Strategies:
  random        4 random candidates
  colony_v05    the colony decides with the NOVELTY of the plasmodial memory (it stopped too early)
  colony_v06_no_scouts   novelty OR recent inspection error (eho/active.py: InspectionValue)
  colony_v06    the above + scouts: if the colony abstains, it inspects 1 candidate whose
                neighborhood has not been inspected yet (stopping requires evidence that it already predicts well)

Usage: python experiments/exp_active_v06.py <blood|advdiff1d> <seed> [base_epochs]
"""
import copy, json, sys
import torch

sys.path.insert(0, ".")
from eho import Twin
from eho.domains import concat, subset

ROUNDS, BUDGET, N_KNOWN, N_NEW = 4, 4, 24, 6


def config(name, seed, epochs):
    if name == "blood":
        dom = {"name": "blood", "simulators": [{"simulator": "quemada"}, {"simulator": "carreau"}],
               "regimes": ["healthy", "t2d"]}
    else:
        dom = {"name": "advdiff1d", "regimes": ["diffusive", "advective"]}
    return {"name": f"exp_{name}", "domain": dom, "colony": {"n_agents": 4},
            "training": {"epochs": epochs, "seed": seed},
            "active": {"budget": BUDGET, "use_error": True}}


def new_kw(name):
    return {"H_range": (0.55, 0.70)} if name == "blood" else {"k_min": 4}


if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    base = Twin.from_config(config(name, seed, epochs))
    regs = base.cfg.domain.regimes
    n_src = len(base.domains)
    # validation and test with the "real" simulator in blood (geometric mean of both)
    vk = {"simulator": "real"} if name == "blood" else {}
    known_t, new_t = base.domain_variant(0, **vk), base.domain_variant(0, **vk, **new_kw(name))
    treg = (lambda i: "prediabetes") if name == "blood" else (lambda i: regs[i % 2])
    val = concat(*[known_t.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(regs)])
    test_known = concat(*[known_t.generate(1, 10, treg(i), 7000 + i) for i in range(16)])
    test_new = concat(*[new_t.generate(1, 10, treg(i), 7500 + i) for i in range(16)])
    base.train(val=val)

    def pool(r, a):
        """Candidates of round r as agent a would simulate them (with ITS source)."""
        kn, nw = base.domain_variant(a % n_src), base.domain_variant(a % n_src, **new_kw(name))
        parts = [kn.generate(1, 8, regs[i % 2], 100000 * seed + 1000 * r + i) for i in range(N_KNOWN)]
        parts += [nw.generate(1, 8, regs[i % 2], 100000 * seed + 1000 * r + 500 + i) for i in range(N_NEW)]
        return concat(*parts)

    def evaluate(g):
        k, n = g.evaluate(test_known), g.evaluate(test_new)
        return {"known_scalars": k["scalars_MAE"], "known_fields": k["fields_L2rel"],
                "new_scalars": n["scalars_MAE"], "new_fields": n["fields_L2rel"]}

    res = {"domain": name, "seed": seed, "initial": evaluate(base), "strategies": {}}
    print("initial", res["initial"], flush=True)
    strats = sys.argv[4].split(",") if len(sys.argv) > 4 else ["random", "colony_v05", "colony_v06"]
    out = f"results/active_v06_{name}_s{seed}.json"
    try:
        res["strategies"] = json.load(open(out))["strategies"]       # keep strategies already run
    except Exception:
        pass
    for strat in strats:
        g = copy.deepcopy(base)
        if strat == "colony_v05":
            g.value.err = None                       # novelty only
        if strat == "colony_v06_no_scouts":
            g.cfg.active.scouts = 0
        gen = torch.Generator().manual_seed(seed)
        hist, total = [], 0
        for r in range(ROUNDS):
            pools = [pool(r, a) for a in range(len(g.agents))]
            eps = pools[0]["episode"].unique()
            if strat == "random":
                ids = eps[torch.randperm(eps.numel(), generator=gen)[:BUDGET]].tolist()
                info = []
            else:
                info = g.propose(pools[0], seed=100 * seed + r)
                ids = [e["episode"] for e in info]
            n_new = sum(1 for e in ids if e >= N_KNOWN)
            if ids:
                new_data = [subset(p, torch.nonzero(torch.isin(p["episode"], torch.tensor(ids))).flatten())
                          for p in pools]
                g.incorporate(new_data)
            total += len(ids)
            ev = evaluate(g)
            ev.update({"round_no": r, "simulations": len(ids), "accumulated": total, "chosen_new": n_new,
                       "values": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k != "episode"} for e in info]})
            hist.append(ev)
            print(strat, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items() if k != "values"},
                  flush=True)
        res["strategies"][strat] = hist
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
