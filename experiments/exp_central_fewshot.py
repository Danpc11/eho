"""Experiment F: few-shot adaptation (memory) in two domains.

Training on two regimes; test on NEW EPISODES from a third, intermediate regime
(new patients / new fluids with hidden parameters). For each test episode, k labeled
examples (context) are given and the error is measured on the rest.

Variants:
  no memory          k = 0 (cannot adapt)
  fine-tuning        no memory + 30 gradient steps with the k examples of each episode
  episodic           in-context memory, no gradients
  full               episodic + neural (Titans) + plasmodial
  oracle             sees the hidden parameters (upper bound), no memory
Usage: python experiments/exp_central_fewshot.py <domain: advdiff1d|blood> <seed> [epochs]
"""
import json, sys, time
import torch

sys.path.insert(0, ".")
from eho import default_device
from eho.domains import AdvectionDiffusion1D, Blood, concat
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot, finetune_fewshot

DOMS = {"advdiff1d": (AdvectionDiffusion1D, ["diffusive", "advective"], "mixed", 5),
        "blood": (Blood, ["healthy", "t2d"], "prediabetes", 2)}
KS = [0, 2, 5]

if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    Dom, train_regs, test_reg, dv = DOMS[name]
    dev = default_device()
    res = {"domain": name, "seed": seed, "variants": {}}

    def data(dom):
        tr = concat(*[dom.generate(60, 8, r, seed=1000 * seed + i) for i, r in enumerate(train_regs)])
        va = concat(*[dom.generate(10, 8, r, seed=1000 * seed + 10 + i) for i, r in enumerate(train_regs)])
        te = dom.generate(20, 12, test_reg, seed=777)          # same test set for all seeds
        return tr, va, te

    for variant in ["no memory", "episodic", "full", "oracle"]:
        torch.manual_seed(seed)
        dom = Dom(**({"params_visible": True} if (variant == "oracle" and name == "advdiff1d") else
                     {"theta_visible": True} if variant == "oracle" else {}))
        tr, va, te = data(dom)
        mem = {"no memory": "none", "oracle": "none", "episodic": "episodic", "full": "full"}[variant]
        factory = lambda: EHOCentral(dom, memory=mem, d_val=dv).to(dev)
        m = factory()
        t0 = time.time()
        fit_central(m, tr, va, epochs=epochs, eco_warmup=5)
        row = {"seconds": round(time.time() - t0, 1), "species": int(m.moe.active.sum())}
        for k in KS:
            row[f"k={k}"] = evaluate_fewshot(m, te, k)
        if variant == "no memory":
            state = {k: v.clone() for k, v in m.state_dict().items()}
            for k in KS[1:]:
                row[f"finetune k={k}"] = finetune_fewshot(factory, state, te, k)
        if m.memory is not None and m.memory.mpc is not None:
            row["mpc"] = m.memory.mpc.stats()
        res["variants"][variant] = row
        print(name, seed, variant, json.dumps({k: v for k, v in row.items()}, ensure_ascii=False), flush=True)
    json.dump(res, open(f"results/central_fewshot_{name}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
