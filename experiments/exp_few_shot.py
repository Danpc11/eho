"""Claim 1 (v0.7): adaptation to a new episode with k examples, without retraining.

Variants with the SAME core and the same data:
    no memory              k is not used
    episodic memory        attention over (key, outcome) of the context: the attentive neural process
    full memory            episodic + long-term neural + plasmodial
    tuned fine-tuning      on the model without memory; steps, rate and "everything"/"head" chosen on validation
The error and the adaptation seconds per episode (the cost of each option) are reported.

    PYTHONPATH=. python3 experiments/exp_few_shot.py burgers1d 0 [epochs]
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
from eho.baselines import tuned_finetune, memory_adaptation_cost
from eho.mixture import memory_predictions, finetune_predictions, FastSlowArbiter, MultiArbiter, errors

SETUP = {
    "blood": dict(dom={}, train=["healthy", "t2d"], test="prediabetes"),
    "advdiff1d": dict(dom={}, train=["diffusive", "advective"], test="mixed"),
    "burgers1d": dict(dom={}, train=["viscous", "low_viscosity"], test="intermediate"),
}
KS = [0, 1, 2, 5]


RATE = os.environ.get("EHO_RATE", "constant")       # cosine: learning-rate decay (v0.9)
ETQ = "cos" if RATE == "cosine" else ""


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    s = SETUP[name]
    t0 = time.time()
    dom = create_domain(name, **s["dom"])
    tr = concat(*[dom.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(s["train"])])
    va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(s["train"])])
    va_t = dom.generate(8, 12, s["test"], 1000 * seed + 70)            # validation for fine-tuning
    te = dom.generate(20, 12, s["test"], 1000 * seed + 90)
    dv = int(dom.memory_values({k: v[:2] for k, v in tr.items()}).shape[-1])
    res = {"domain": name, "seed": seed, "variants": {}}
    models = {}
    for mem in ("none", "episodic", "full"):
        torch.manual_seed(seed)
        m = EHOCentral(dom, memory=mem, d_val=dv)
        fit_central(m, tr, va, epochs=epochs, schedule=RATE)
        m.eval()
        models[mem] = m
        row = {f"k={k}": evaluate_fewshot(m, te, k) for k in KS}
        row["adaptation_seconds_k=5"] = memory_adaptation_cost(m, te, 5)
        res["variants"][f"memory_{mem}"] = row
        print(mem, {k: {kk: round(vv, 4) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 4)
                    for k, v in row.items()}, flush=True)
    m0 = models["none"]
    factory = lambda: EHOCentral(dom, memory="none", d_val=dv)
    state = m0                                   # copied whole (variable-size memory buffers)
    grid = [dict(steps=st, lr=lr, mode=md) for st in (10, 30) for lr in (1e-3, 3e-3) for md in ("everything", "head")]
    row = {}
    for k in (1, 2, 5):
        row[f"k={k}"] = tuned_finetune(factory, state, va_t, te, k, grid=grid, seed=seed)
        print("fine-tuning", k, row[f"k={k}"], flush=True)
    res["variants"]["tuned_finetune"] = row
    # v0.8: fast-slow arbiter (full memory + fine-tuning) with validation weights per k
    row = {}
    for k in (1, 2, 5):
        h = {kk: v for kk, v in res["variants"]["tuned_finetune"][f"k={k}"]["hyperparameters"].items()}
        arb = FastSlowArbiter().fit(memory_predictions(models["full"], va_t, k, seed),
                                       finetune_predictions(factory, state, va_t, k, seed=seed, **h))
        mem = memory_predictions(models["full"], te, k, seed)
        ft = finetune_predictions(factory, state, te, k, seed=seed, **h)
        S, F = arb.combine(mem, ft)
        row[f"k={k}"] = {**errors(S, F, mem[2], mem[3]), "memory_weight": arb.a_s.tolist()}
        print("mixture", k, row[f"k={k}"], flush=True)
    res["variants"]["fast_slow_mixture"] = row
    # v0.9: arbiter among episodic memory, full memory and fine-tuning
    row = {}
    for k in (1, 2, 5):
        h = res["variants"]["tuned_finetune"][f"k={k}"]["hyperparameters"]
        mv = [memory_predictions(models[m_], va_t, k, seed) for m_ in ("episodic", "full")]
        val = mv + [finetune_predictions(factory, state, va_t, k, seed=seed, **h)]
        arb = MultiArbiter().fit(val, mv[0][2], mv[0][3])
        mt = [memory_predictions(models[m_], te, k, seed) for m_ in ("episodic", "full")]
        S, F = arb.combine(mt + [finetune_predictions(factory, state, te, k, seed=seed, **h)])
        row[f"k={k}"] = {**errors(S, F, mt[0][2], mt[0][3]), "scalar_weights": arb.w_s.mean(1).tolist()}
        print("triple arbiter", k, row[f"k={k}"], flush=True)
    res["variants"]["arbiter_triple"] = row
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/few_shot_{name}{ETQ}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
