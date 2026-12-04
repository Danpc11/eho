"""Bayesian memory and target-oriented measurement design (v0.10).

Patients from an unseen intermediate regime. For each patient: 4 TARGET conditions (what we want to
predict) and 8 candidate conditions that could be measured on them.

A. Few-shot (random measurements, k = 0, 1, 2, 5): error on the target of
     base (no measurements), EHO memory (ensemble mean with context) and Bayesian memory;
     for the Bayesian one, also coverage of the 95 % interval (uncertainty calibration).
B. What to measure (k = 1, 2, 3 chosen measurements): error on the target with the Bayesian memory by
     selection criterion: random, disagreement between agents (the v0.8 probing), D-optimal (information
     about the latent state) and target-oriented (variance reduction of the target).

    PYTHONPATH=. python3 experiments/exp_bayes_memory.py burgers1d 0 [epochs]
"""
import json
import os
import sys

import torch

sys.path.insert(0, ".")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho import Twin
from eho.domains import concat, subset

SETUP = {"blood": (["healthy", "t2d"], "prediabetes", [{"simulator": "quemada"}, {"simulator": "carreau"}]),
         "advdiff1d": (["diffusive", "advective"], "mixed", None), "burgers1d": (["viscous", "low_viscosity"], "intermediate", None)}
BASE, N_PAT, N_OBJ = 70_000_000, 30, 4


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    regs, inter, sims = SETUP[name]
    dom = {"name": name, "regimes": regs}
    if sims:
        dom["simulators"] = sims
    g = Twin.from_config({"name": f"mb_{name}", "domain": dom, "colony": {"n_agents": 4},
                             "training": {"epochs": epochs, "seed": seed,
                                               "rate": os.environ.get("EHO_RATE", "constant")}}).train(verbose=False)
    g.fit_bayesian_memory(r=4)
    d0 = g.domain_variant(0)
    gen = torch.Generator().manual_seed(seed)
    A = {m: {k: [] for k in (0, 1, 2, 5)} for m in ("base", "eho_memory", "bayes")}
    cov = {k: [] for k in (0, 1, 2, 5)}
    Bres = {c: {k: [] for k in (1, 2, 3)} for c in ("random", "disagreement", "d_optimal", "target")}
    var_obj = {c: {k: [] for k in (1, 2, 3)} for c in Bres}
    for i in range(N_PAT):
        ep = d0.generate(1, 12, inter if i % 2 else regs[(i // 2) % len(regs)], BASE + 1000 * seed + i)
        obj, pool = subset(ep, torch.arange(N_OBJ)), subset(ep, torch.arange(N_OBJ, 12))
        y = obj["scalars"]
        mae = lambda p: float((p - y).abs().mean())
        for k in (0, 1, 2, 5):
            ctx = subset(pool, torch.randperm(8, generator=gen)[:k]) if k else None
            rb = g.predict_bayes(obj, ctx)
            A["base"][k].append(mae(rb["base"]))
            A["bayes"][k].append(mae(rb["scalars"]))
            A["eho_memory"][k].append(mae(torch.stack([a(obj, context=ctx)["scalars"].cpu() for a in g.agents]).mean(0)))
            cov[k].append(float(((rb["scalars"] - y).abs() <= 1.96 * rb["std"]).float().mean()))
        P = torch.stack([a(pool)["scalars"].cpu() for a in g.agents])
        disagr = (P / g.scale).var(0).mean(-1).argsort(descending=True).tolist()
        for k in (1, 2, 3):
            for c in Bres:
                if c == "disagreement":
                    idx = disagr[:k]
                    d = g.design_measurements(pool, obj, n=0)
                else:
                    d = g.design_measurements(pool, obj, n=k, criterion=c)
                    idx = d["indices"] if c != "random" else torch.randperm(8, generator=gen)[:k].tolist()
                rb = g.predict_bayes(obj, subset(pool, torch.tensor(idx)))
                Bres[c][k].append(mae(rb["scalars"]))
                var_obj[c][k].append(float((rb["std"] ** 2).mean()))
    mean = lambda x: float(torch.tensor(x).mean())
    res = {"domain": name, "seed": seed, "patients": N_PAT,
           "A_few_shot": {m: {str(k): mean(v) for k, v in d.items()} for m, d in A.items()},
           "A_coverage_95_bayes": {str(k): mean(v) for k, v in cov.items()},
           "B_what_to_measure": {c: {str(k): mean(v) for k, v in d.items()} for c, d in Bres.items()},
           "B_predicted_target_variance": {c: {str(k): mean(v) for k, v in d.items()} for c, d in var_obj.items()}}
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/bayes_memory_{name}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, {a: ({kk: round(x, 4) for kk, x in b.items()} if isinstance(b, dict) else round(b, 3)) for a, b in v.items()}, flush=True)


if __name__ == "__main__":
    main()
