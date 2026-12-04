"""What should the colony return? (v0.9.4)

Up to v0.9.3 the calibrated predictor always returned the mean of the agents (the internal quorum of 1.01
prevented the winner of the dynamics from changing the prediction). Here we compare, with the same agents
and the same coverage threshold (80 % on validation):
    mean        arithmetic mean of the agents
    weighted    mean weighted by the inspection confidence
    winner      center of the option with the most support in the colony dynamics
on known cases and on an unseen intermediate regime.

    PYTHONPATH=. python3 experiments/exp_collective_prediction.py burgers1d 0 [epochs]
"""
import json
import os
import sys

import torch

sys.path.insert(0, ".")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho import Twin
from eho.domains import concat
from eho.colony import ColonyPredictor
from eho.hive import predict_with_inspection

SETUP = {"blood": (["healthy", "t2d"], "prediabetes", [{"simulator": "quemada"}, {"simulator": "carreau"}]),
         "advdiff1d": (["diffusive", "advective"], "mixed", None), "burgers1d": (["viscous", "low_viscosity"], "intermediate", None)}
BASE = 30_000_000                                     # test seeds far from training and validation


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    regs, inter, sims = SETUP[name]
    dom = {"name": name, "regimes": regs}
    if sims:
        dom["simulators"] = sims
    g = Twin.from_config({"name": f"pc_{name}", "domain": dom, "colony": {"n_agents": 4},
                             "training": {"epochs": epochs, "seed": seed,
                                               "rate": os.environ.get("EHO_RATE", "constant")}}).train(verbose=False)
    d0 = g.domain_variant(0)
    sets = {"known": concat(*[d0.generate(1, 8, regs[i % len(regs)], BASE + 1000 * seed + i) for i in range(24)]),
            "intermediate": concat(*[d0.generate(1, 8, inter, BASE + 1000 * seed + 500 + i) for i in range(24)])}
    Pv, Yv, CEv = predict_with_inspection(g.agents, g.validation, k=2)
    res = {"domain": name, "seed": seed, "modes": {}}
    for mode in ("mean", "weighted", "winner"):
        pr = ColonyPredictor(g.scale, mode=mode).fit(Pv, Yv, CEv, target_coverage=0.8)
        row = {}
        for k, ds in sets.items():
            P, Y, CE = predict_with_inspection(g.agents, ds, k=2)
            pred, ok, _ = pr.predict(P, CE)
            err = (pred - Y).abs().mean(-1)
            row[k] = {"MAE": float(err.mean()), "MAE_accepted": float(err[ok].mean()) if ok.any() else float("nan"),
                      "coverage": float(ok.float().mean()), "MAE_agents": float((P - Y).abs().mean())}
        res["modes"][mode] = row
        print(mode, {k: {a: round(b, 4) for a, b in v.items()} for k, v in row.items()}, flush=True)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/collective_prediction_{name}_s{seed}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
