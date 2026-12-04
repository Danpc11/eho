"""Ecology of experts (v0.8): when does it help, and why?

Continual learning in blood: healthy -> prediabetes -> T2D, with replay of 5 episodes per previous
stage. Three variants of the same core (no memory, to isolate the ecology):
    no_ecology       router with load balancing
    ecology          Lotka-Volterra from the first epoch (v0.1-v0.7)
    succession       pioneer epochs without Lotka-Volterra and then ecology (v0.8)
After each stage: error on the three tasks (forgetting = increase on the previous ones), active species and
Chesson coexistence diagnostic (ρ < κ_i/κ_j < 1/ρ).

    PYTHONPATH=. python3 experiments/exp_ecology.py 0 [epochs]
"""
import json
import sys
import time

import torch

sys.path.insert(0, ".")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho.domains import Blood, concat, subset
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot
from eho.ecology import chesson_diagnostic

TASKS = ["healthy", "prediabetes", "t2d"]


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    dom = Blood()
    tr = {t: dom.generate(30, 8, t, 1000 * seed + i) for i, t in enumerate(TASKS)}
    va = {t: dom.generate(6, 8, t, 1000 * seed + 50 + i) for i, t in enumerate(TASKS)}
    te = {t: dom.generate(12, 8, t, 9000 + i) for i, t in enumerate(TASKS)}
    res, t0 = {"seed": seed, "variants": {}}, time.time()
    for name, eco, suc in [("no_ecology", False, 0), ("ecology", True, 0), ("succession", True, 5)]:
        torch.manual_seed(seed)
        m = EHOCentral(dom, memory="none", ecology=eco)
        replay, rows = [], []
        for si, t in enumerate(TASKS):
            data = concat(tr[t], *replay) if replay else tr[t]
            v = concat(*[va[k] for k in TASKS[:si + 1]])
            fit_central(m, data, v, epochs=epochs, eco_warmup=5 if si == 0 else 2,
                        succession=suc if si == 0 else 0)
            m.eval()
            err = {k: evaluate_fewshot(m, te[k], 0) for k in TASKS}
            row = {"after": t, **{k: err[k]["scalars_MAE"] + err[k]["fields_L2rel"] for k in TASKS},
                   "species": int(m.moe.active.sum())}
            if eco:
                row["chesson"] = chesson_diagnostic(m, v)
            rows.append(row)
            eps = tr[t]["episode"].unique()[:5]
            replay.append(subset(tr[t], torch.nonzero(torch.isin(tr[t]["episode"], eps)).flatten()))
            print(name, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
        final = rows[-1]
        res["variants"][name] = {"stages": rows, "mean_final_error": sum(final[k] for k in TASKS) / 3,
                                  "healthy_forgetting": final["healthy"] - rows[0]["healthy"]}
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/ecology_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"])


if __name__ == "__main__":
    main()
