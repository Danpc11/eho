"""Efficiency (v0.9): how many simulations, parameters and seconds are needed?

1. Learning curve: error with k = 2 patient examples vs the number of training episodes
   per regime (5, 10, 20, 40), with and without memory. It is the thesis of the paper in one figure:
   if the memory is useful, the curve with memory should reach the same error with fewer simulations.
2. Cost: parameters before and after compacting extinct experts, training seconds and
   inference per sample.
3. Rebuilding the plasmodial memory at the end (v0.7): effect on the readout (rebuild yes/no).

    PYTHONPATH=. python3 experiments/exp_efficiency.py burgers1d 0 [epochs]
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, ".")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho.domains import create_domain, concat
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot

SETUP = {"blood": (["healthy", "t2d"], "prediabetes"), "advdiff1d": (["diffusive", "advective"], "mixed"),
         "burgers1d": (["viscous", "low_viscosity"], "intermediate")}
SIZES = [5, 10, 20, 40]


RATE = os.environ.get("EHO_RATE", "constant")       # cosine: learning-rate decay (v0.9)
ETQ = "cos" if RATE == "cosine" else ""


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    regs, test = SETUP[name]
    dom = create_domain(name)
    full = [dom.generate(max(SIZES), 8, r, 1000 * seed + i) for i, r in enumerate(regs)]
    va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(regs)])
    te = dom.generate(20, 12, test, 1000 * seed + 90)
    dv = int(dom.memory_values({k: v[:2] for k, v in full[0].items()}).shape[-1])
    take = lambda d, n: {k: v[d["episode"] < n] for k, v in d.items()}
    res = {"domain": name, "seed": seed, "curve": {}, "cost": {}, "rebuild": {}}
    for mem in ("none", "episodic", "full"):
        for n in SIZES:
            tr = concat(*[take(d, n) for d in full])
            torch.manual_seed(seed)
            m = EHOCentral(dom, memory=mem, d_val=dv)
            t0 = time.time()
            fit_central(m, tr, va, epochs=epochs, schedule=RATE)
            secs = time.time() - t0
            m.eval()
            e = {f"k={k}": evaluate_fewshot(m, te, k) for k in (0, 2, 5)}
            res["curve"].setdefault(mem, {})[str(n)] = {**e, "seconds": round(secs, 1)}
            print(mem, n, {k: round(v["scalars_MAE"], 4) for k, v in e.items()}, round(secs, 1), flush=True)
            if n == max(SIZES):
                p0 = sum(p.numel() for p in m.parameters())
                t0 = time.time()
                with torch.no_grad():
                    for _ in range(5):
                        m(te)
                ms = (time.time() - t0) / 5 / te["episode"].numel() * 1000
                ref = m(te)["scalars"].clone() if mem == "none" else None
                saving = m.compact()
                same = bool(torch.allclose(ref, m(te)["scalars"], atol=1e-5)) if ref is not None else None
                res["cost"][mem] = {"parameters": p0, "compact_parameters": p0 - saving,
                                     "species": int(m.moe.active.sum()), "ms_per_sample": round(ms, 3),
                                     "prediction_equal_after_compact": same}
                print("cost", mem, res["cost"][mem], flush=True)
    for rb in (True, False):                                   # effect of rebuilding the plasmodial memory
        tr = concat(*full)
        torch.manual_seed(seed)
        m = EHOCentral(dom, memory="full", d_val=dv)
        fit_central(m, tr, va, epochs=epochs, rebuild=rb, schedule=RATE)
        m.eval()
        res["rebuild"][str(rb)] = {f"k={k}": evaluate_fewshot(m, te, k) for k in (0, 2, 5)}
        print("rebuild", rb, {k: round(v["scalars_MAE"], 4) for k, v in res["rebuild"][str(rb)].items()}, flush=True)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/efficiency_{name}{ETQ}_s{seed}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
