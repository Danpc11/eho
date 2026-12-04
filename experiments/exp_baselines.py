"""Operator baselines and ablation of the Hopfield core (v0.10.2).

Same data, splits, epochs, optimizer and loss for all (those of exp_few_shot.py):
trained on two regimes and tested on an unseen intermediate one.

    EHO                          Hopfield core, full memory
    EHO, attention core          the same with a conventional transformer instead of the Hopfield core
    EHO, shared attention        the same attention block at every step (recurrent, like Hopfield)
    EHO, no core                 the sliced states do not interact
    EHO, no memory               adaptation by fine-tuning only
    Transolver, FNO, DeepONet, MLP per point      own compact implementations (eho/operators.py)

With k = 0 nobody sees measurements of the patient. With k = 2 and 5, the models with memory read the context (without
gradients) and the others are fine-tuned per patient with hyperparameters chosen on validation.

    PYTHONPATH=. python3 experiments/exp_baselines.py burgers1d 0 [epochs]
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
from eho.baselines import tuned_finetune
from eho.operators import OPERATORS, create_operator, fit_operator, n_parameters

SETUP = {
    "blood": dict(train=["healthy", "t2d"], test="prediabetes"),
    "advdiff1d": dict(train=["diffusive", "advective"], test="mixed"),
    "burgers1d": dict(train=["viscous", "low_viscosity"], test="intermediate"),
    "glucose": dict(train=["healthy", "t2d"], test="prediabetes"),          # v0.12
}
KS = (2, 5)
RATE = os.environ.get("EHO_RATE", "constant")
ETQ = "cos" if RATE == "cosine" else ""
CORES = {"eho": "hopfield", "eho_attention_core": "attention", "eho_shared_attention": "shared_attention",
           "eho_no_core": "none"}
GRID = [dict(steps=st, lr=lr, mode="everything") for st in (10, 30) for lr in (1e-3, 3e-3)]


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    s = SETUP[name]
    t0 = time.time()
    dom = create_domain(name)
    tr = concat(*[dom.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(s["train"])])
    va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(s["train"])])
    va_t = dom.generate(8, 12, s["test"], 1000 * seed + 70)            # validation for fine-tuning
    te = dom.generate(20, 12, s["test"], 1000 * seed + 90)
    dv = int(dom.memory_values({k: v[:2] for k, v in tr.items()}).shape[-1])
    res = {"domain": name, "seed": seed, "epochs": epochs, "rate": RATE, "models": {}}

    def annotate(etq, row):
        res["models"][etq] = row
        print(etq, json.dumps({k: (round(v["scalars_MAE"], 4), round(v["fields_L2rel"], 4)) if isinstance(v, dict)
                               and "scalars_MAE" in v else v for k, v in row.items()}, ensure_ascii=False), flush=True)

    for etq, core in CORES.items():                                   # with memory: they read the context
        torch.manual_seed(seed)
        m = EHOCentral(dom, memory="full", d_val=dv, core=core)
        t = time.perf_counter()
        fit_central(m, tr, va, epochs=epochs, schedule=RATE)
        seg = time.perf_counter() - t
        m.eval()
        row = {f"k={k}": evaluate_fewshot(m, te, k, seed) for k in (0, *KS)}
        row.update(adaptation="memory", parameters=n_parameters(m), training_seconds=round(seg, 1))
        m.compact()
        row["compact_parameters"] = n_parameters(m)
        annotate(etq, row)

    def without_context(etq, m, seg):                                        # no memory: fine-tuning
        row = {"k=0": evaluate_fewshot(m, te, 0, seed)}
        for k in KS:
            row[f"k={k}"] = tuned_finetune(None, m, va_t, te, k, grid=GRID, seed=seed)
        row.update(adaptation="fine-tuning", parameters=n_parameters(m), training_seconds=round(seg, 1))
        annotate(etq, row)

    torch.manual_seed(seed)
    m = EHOCentral(dom, memory="none", d_val=dv)
    t = time.perf_counter()
    fit_central(m, tr, va, epochs=epochs, schedule=RATE)
    without_context("eho_no_memory", m.eval(), time.perf_counter() - t)
    for label in OPERATORS:
        torch.manual_seed(seed)
        try:
            m = create_operator(label, dom, example=tr)
        except ValueError as e:
            res["models"][label] = {"not_applicable": str(e)}
            print(label, "not applicable:", e, flush=True)
            continue
        log = fit_operator(m, tr, epochs=epochs, schedule=RATE)
        without_context(label, m, log["seconds"])
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/baselines_{name}{ETQ}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
