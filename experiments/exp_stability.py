"""Training stability (v0.9): ecology yes/no x constant/cosine rate, 3 seeds.

    PYTHONPATH=. python3 experiments/exp_stability.py
"""
import sys, json, torch, time
sys.path.insert(0, ".")
from eho.domains import create_domain, concat
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot
SET = {"blood": (["healthy", "t2d"], "prediabetes"), "burgers1d": (["viscous", "low_viscosity"], "intermediate")}
res = {}
for name in ("blood", "burgers1d"):
    regs, test = SET[name]; dom = create_domain(name)
    for seed in (0, 1, 2):
        tr = concat(*[dom.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(regs)])
        va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(regs)])
        te = dom.generate(20, 12, test, 1000 * seed + 90)
        for eco in (True, False):
            for sch in ("constant", "cosine"):
                torch.manual_seed(seed)
                m = EHOCentral(dom, memory="none", ecology=eco)
                fit_central(m, tr, va, epochs=20, schedule=sch); m.eval()
                e = evaluate_fewshot(m, te, 0)
                res.setdefault(name, {}).setdefault(f"eco={eco},lr={sch}", []).append([e["scalars_MAE"], e["fields_L2rel"]])
                print(name, seed, eco, sch, round(e["scalars_MAE"], 4), round(e["fields_L2rel"], 4), flush=True)
json.dump(res, open("results/stability.json", "w"), indent=1)
