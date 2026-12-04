"""Claim 3 (v0.7): what to simulate, with the SAME budget for all strategies.

Protocol (fixes v0.4-v0.6, where random spent 16 simulations and the colony 4-12):
    - Pool per round: N_KNOWN episodes from the training regimes and N_NEW from a
      new regime (visible shift). Random picks from an unbalanced pool, as in practice.
    - Each baseline strategy spends exactly BUDGET per round; the error is recorded
      after each round: error curve against accumulated simulations.
    - The colony may spend less (it decides to stop). Its result is compared with the curves of the
      others at the number of simulations that IT spent (not against the full budget).
    - Stopping rule: regret = colony error when stopping - minimum of the greedy value
      curve (same signal, no bees) up to that number of simulations.

    PYTHONPATH=. python3 experiments/exp_budget.py advdiff1d 0 [epochs] [strategies]
Strategies: random, greedy_novelty, greedy_value, variance, coreset, colony (also colony_v08, colony_measured)
"""
import copy
import json
import sys
import time

import torch

sys.path.insert(0, ".")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho import Twin
from eho.domains import concat, subset
from eho.baselines import select

import os
ROUNDS, BUDGET, N_KNOWN, N_NEW = 4, 4, 24, 6
# EHO_EXHAUST=r: from round r on the pool no longer brings new cases (only known ones). It is the
# scenario where stopping is correct: it measures how many simulations the stopping rule saves.
EXHAUST = int(os.environ.get("EHO_EXHAUST", "-1"))
if EXHAUST >= 0:
    ROUNDS = 6
NEW = {"blood": {"H_range": (0.55, 0.70)}, "advdiff1d": {"k_min": 4}, "burgers1d": {"k_min": 4}}
DOMAIN = {
    "blood": {"name": "blood", "simulators": [{"simulator": "quemada"}, {"simulator": "carreau"}],
               "regimes": ["healthy", "t2d"]},
    "advdiff1d": {"name": "advdiff1d", "regimes": ["diffusive", "advective"]},
    "burgers1d": {"name": "burgers1d", "regimes": ["viscous", "low_viscosity"]},
}
ALL = ["random", "greedy_novelty", "greedy_value", "variance", "coreset", "colony", "colony_v08",
         "colony_measured"]


def stop_regret(col, ref, key="new_scalars"):
    """Colony stopping rule vs the greedy value (same signal, no bees):
    a_same_sims: colony error - greedy curve interpolated at the simulations it spent
              (negative = the colony chooses better per simulation);
    stopping_loss: colony error - greedy error with the full budget
              (positive = stopping cost accuracy; it is the price of the savings)."""
    n, e = col[-1]["accumulated"], col[-1][key]
    xs, ys = [h["accumulated"] for h in ref], [h[key] for h in ref]
    j = max(i for i, x in enumerate(xs) if x <= n)
    y = ys[j] if j == len(xs) - 1 or xs[j] == n else ys[j] + (ys[j + 1] - ys[j]) * (n - xs[j]) / (xs[j + 1] - xs[j])
    return {"simulations": n, "greedy_simulations": xs[-1], "new_error": e,
            "greedy_same_sims": y, "a_same_sims": e - y,
            "greedy_full_budget": ys[-1], "stopping_loss": e - ys[-1]}


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    strats = sys.argv[4].split(",") if len(sys.argv) > 4 else ALL
    t0 = time.time()
    cfg = {"name": f"presupuesto_{name}", "domain": DOMAIN[name], "colony": {"n_agents": 4},
           "training": {"epochs": epochs, "seed": seed, "rate": os.environ.get("EHO_RATE", "constant")},
           "active": {"budget": BUDGET}}
    base = Twin.from_config(cfg).train(verbose=False)
    regs = base.cfg.domain.regimes
    n_src = len(base.domains)
    vk = {"simulator": "pries"} if name == "blood" else {}         # in blood, the truth is a 3rd model
    known_t, new_t = base.domain_variant(0, **vk), base.domain_variant(0, **vk, **NEW[name])
    # v0.9.4: test and pool seeds far from the training ones (1000 s + i), which with
    # seed = 0 coincided with the first ones of the pool (100000 s + 1000 r + i)
    test_known = concat(*[known_t.generate(1, 10, regs[i % len(regs)], 20_000_000 + 1000 * seed + i) for i in range(16)])
    test_new = concat(*[new_t.generate(1, 10, regs[i % len(regs)], 20_500_000 + 1000 * seed + i) for i in range(16)])

    def pool(r, a):
        kn = base.domain_variant(a % n_src)
        nw = base.domain_variant(a % n_src, **NEW[name])
        parts = [kn.generate(1, 8, regs[i % len(regs)], 10_000_000 + 100000 * seed + 1000 * r + i) for i in range(N_KNOWN)]
        which = kn if (EXHAUST >= 0 and r >= EXHAUST) else nw           # exhausted pool: the "new" ones are known
        parts += [which.generate(1, 8, regs[i % len(regs)], 10_000_000 + 100000 * seed + 1000 * r + 500 + i) for i in range(N_NEW)]
        return concat(*parts)

    def evaluate(g):
        k, n = g.evaluate(test_known), g.evaluate(test_new)
        ck, cn = g.evaluate_collective(test_known), g.evaluate_collective(test_new)
        # *_scalars and *_fields: mean of the individual agent errors (as up to v0.9.3);
        # *_ensemble and *_colony: error of the joint predictor (v0.9.4)
        return {"known_scalars": k["scalars_MAE"], "known_fields": k["fields_L2rel"],
                "new_scalars": n["scalars_MAE"], "new_fields": n["fields_L2rel"],
                "known_ensemble": ck["MAE_ensemble"], "new_ensemble": cn["MAE_ensemble"],
                "new_colony": cn["MAE_colony"], "new_coverage": cn["coverage"]}

    from eho.domains import assert_disjoint
    for i_tr, tr in enumerate(base.training_data or []):
        assert_disjoint(tr, pool(0, i_tr), "training and pool")
        assert_disjoint(tr, test_known, "training and test")
    res = {"domain": name, "seed": seed, "budget_per_round": BUDGET, "rounds": ROUNDS,
           "initial": evaluate(base), "strategies": {}}
    for strat in strats:
        g = copy.deepcopy(base)
        if strat == "colony_measured":                         # v0.10: stop by measured gain
            g.cfg.active.stopping, g.cfg.active.gain = "mvt", "measured"
            g.cfg.active.total_budget = ROUNDS * BUDGET
        if strat == "colony_v08":
            g.cfg.active.stopping = "mvt"                       # foraging + urgency + minimum discovery
            g.cfg.active.total_budget = ROUNDS * BUDGET
        gen = torch.Generator().manual_seed(seed)
        hist, total = [{"round_no": -1, "accumulated": 0, **res["initial"]}], 0
        for r in range(ROUNDS):
            pools = [pool(r, a) for a in range(len(g.agents))]
            ids = select("colony" if strat in ("colony_v08", "colony_measured") else strat, g, pools[0], BUDGET, gen=gen)
            n_new = sum(1 for e in ids if e >= N_KNOWN) if not (EXHAUST >= 0 and r >= EXHAUST) else 0
            if ids:
                g.incorporate([subset(p, torch.nonzero(torch.isin(p["episode"], torch.tensor(ids))).flatten())
                              for p in pools])
            total += len(ids)
            ev = evaluate(g) if ids else {k: v for k, v in hist[-1].items() if k not in ("round_no", "accumulated", "new_ones")}
            hist.append({"round_no": r, "accumulated": total, "new_ones": n_new, **ev})
            print(strat, r, total, n_new, {k: round(v, 4) for k, v in ev.items()}, flush=True)
        res["strategies"][strat] = hist
    for c in ("colony", "colony_v08", "colony_measured"):
        if c in res["strategies"] and "greedy_value" in res["strategies"]:
            res[f"{c}_stopped"] = stop_regret(res["strategies"][c], res["strategies"]["greedy_value"])
    res["seconds"] = round(time.time() - t0, 1)
    res["exhausts_in_round"] = EXHAUST
    tag = ("" if strats == ALL else "_" + "-".join(strats)) + (f"_exhaust{EXHAUST}" if EXHAUST >= 0 else "")
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/budget_{name}_s{seed}{tag}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
