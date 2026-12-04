"""Experiment B: continual learning healthy -> prediabetes -> T2D.

Both models receive the same replay (40 samples per previous task).
Measures the error on each task after each stage (forgetting = increase in error).
"""
import json, sys
import torch

sys.path.insert(0, ".")
from eho.data.synthetic import make_dataset, concat, subset
from eho import default_device
from eho.model import EHO
from eho.train import fit, evaluate

TASKS = ["healthy", "prediabetes", "t2d"]

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    train = {t: make_dataset(400, t, seed=100 + i + 1000 * seed) for i, t in enumerate(TASKS)}
    val = {t: make_dataset(100, t, seed=200 + i + 1000 * seed) for i, t in enumerate(TASKS)}
    test = {t: make_dataset(300, t, seed=300 + i) for i, t in enumerate(TASKS)}
    out = {}
    for name, eco in [("EHO full", True), ("no ecology", False)]:
        torch.manual_seed(seed)
        m = EHO(use_ecology=eco).to(default_device())
        replay, rows, species = None, [], []
        for si, t in enumerate(TASKS):
            v = concat(*[val[k] for k in TASKS[:si + 1]])
            log = fit(m, train[t], v, epochs=epochs, verbose=False, replay=replay,
                      eco_warmup=5 if si == 0 else 2, invade_every=3)
            row = {k: evaluate(m, test[k]) for k in TASKS}
            rows.append({"after": t, **{k: row[k]["log_eta_MAE"] + row[k]["cfl_MAE"] + row[k]["fields_L2rel"] for k in TASKS}})
            species.append(int(m.moe.active.sum()))
            keep = subset(train[t], torch.arange(40))
            replay = keep if replay is None else concat(replay, keep)
            print(name, rows[-1], "species", species[-1], flush=True)
        out[name] = {"matrix": rows, "species": species}
    json.dump(out, open("results/continual_s%d.json" % seed, "w"), ensure_ascii=False, indent=1)
