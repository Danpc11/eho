"""Does the system depend on the core? Bayesian memory and abstention mounted on several predictors (v0.10.3).

On each base predictor (EHO, EHO without core, FNO, Transolver, DeepONet), trained the same way as in
exp_baselines.py (same data, seeds and splits), the Bayesian memory of scalars and
fields (eho/bayes_memory.py) is fitted WITHOUT touching the predictor, and measured on patients from an unseen regime:

  A. Gradient-free adaptation with k = 0, 2 and 5 measurements: scalar and field error, and coverage of the
     95 % interval. References with the same predictor: its own adaptation (memory readout in
     the EHO; tuned fine-tuning in the others).
  B. Abstention with k = 2: does the predictive SD rank the failures? Failure AUROC and risk when accepting
     the safest half. Failure: mean scalar error, in units of the preregistration tolerance, > 1.
     The certificate is not computed (it needs a separate calibration set).

    PYTHONPATH=. python3 experiments/exp_system_over_predictor.py burgers1d 0 [epochs]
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
from eho.domains.base import split_episodes, subset
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot
from eho.baselines import tuned_finetune, auroc
from eho.operators import create_operator, fit_operator
from eho.bayes_memory import fit_bayes_field_memory, predict_bayes_fields
from eho.preregistration import for_domain

SETUP = {
    "blood": dict(train=["healthy", "t2d"], test="prediabetes"),
    "advdiff1d": dict(train=["diffusive", "advective"], test="mixed"),
    "burgers1d": dict(train=["viscous", "low_viscosity"], test="intermediate"),
    "glucose": dict(train=["healthy", "t2d"], test="prediabetes"),          # v0.12
}
KS = (0, 2, 5)
RATE = os.environ.get("EHO_RATE", "constant")
ETQ = "cos" if RATE == "cosine" else ""
BASES = ("eho", "eho_no_core", "fno", "transolver", "deeponet")
GRID = [dict(steps=st, lr=lr, mode="everything") for st in (10, 30) for lr in (1e-3, 3e-3)]


def errors(pred_s, pred_f, q):
    rel = torch.linalg.vector_norm(pred_f - q["fields"], dim=(1, 2)) / \
        torch.linalg.vector_norm(q["fields"], dim=(1, 2)).clamp(min=1e-6)
    return (pred_s - q["scalars"]).abs(), rel


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    s = SETUP[name]
    t0 = time.time()
    dom = create_domain(name)
    tr = concat(*[dom.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(s["train"])])
    va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(s["train"])])
    va_t = dom.generate(8, 12, s["test"], 1000 * seed + 70)
    te = dom.generate(20, 12, s["test"], 1000 * seed + 90)
    dv = int(dom.memory_values({k: v[:2] for k, v in tr.items()}).shape[-1])
    tol = torch.tensor(for_domain(name)["absolute_tolerance"], dtype=torch.float32)
    res = {"domain": name, "seed": seed, "epochs": epochs, "rate": RATE, "tolerance": tol.tolist(), "bases": {}}
    for base in BASES:
        torch.manual_seed(seed)
        try:
            if base.startswith("eho"):
                m = EHOCentral(dom, memory="full", d_val=dv, core="hopfield" if base == "eho" else "none")
                fit_central(m, tr, va, epochs=epochs, schedule=RATE)
            else:
                m = create_operator(base, dom, example=tr)
                fit_operator(m, tr, epochs=epochs, schedule=RATE)
        except ValueError as e:
            res["bases"][base] = {"not_applicable": str(e)}
            print(base, "not applicable", flush=True)
            continue
        m.eval()
        t = time.perf_counter()
        mb = fit_bayes_field_memory([m], tr, r=4, steps=400, seed=seed)
        row = {"memory_fit_seconds": round(time.perf_counter() - t, 1), "fields_temperature": float(mb.temp.detach()),
                "bayes": {}, "own": {}}
        for k in KS:
            ctx_idx, qry_idx = split_episodes(te, k, seed)
            S, F, cov, sd_all, err_all = [], [], [], [], []
            t = time.perf_counter()
            for e in te["episode"].unique():
                q = subset(te, qry_idx[te["episode"][qry_idx] == e])
                c = subset(te, ctx_idx[te["episode"][ctx_idx] == e]) if k else None
                r = predict_bayes_fields(mb, [m], q, c)
                es, ef = errors(r["scalars"], r["fields"], q)
                S.append(es.mean(-1)); F.append(ef)
                cov.append((es <= 1.96 * r["std"]).float().mean(-1))
                sd_all.append((r["std"] / tol).mean(-1)); err_all.append((es / tol).mean(-1))
            seg = (time.perf_counter() - t) / te["episode"].unique().numel()
            S, F, cov = torch.cat(S), torch.cat(F), torch.cat(cov)
            row["bayes"][f"k={k}"] = {"scalars_MAE": float(S.mean()), "fields_L2rel": float(F.mean()),
                                       "coverage_95": float(cov.mean()), "seconds_per_patient": seg}
            if k == 2:                                                    # B. abstention
                sd, fails = torch.cat(sd_all), torch.cat(err_all) > 1
                order = sd.argsort()
                half = order[: sd.numel() // 2]
                row["abstention_k=2"] = {
                    "failure_rate": float(fails.float().mean()),
                    "failure_auroc": auroc(sd[~fails], sd[fails]) if fails.any() and (~fails).any() else float("nan"),
                    "failure_in_safest_half": float(fails[half].float().mean())}
            if base.startswith("eho"):
                row["own"][f"k={k}"] = evaluate_fewshot(m, te, k, seed)
            elif k:
                row["own"][f"k={k}"] = tuned_finetune(None, m, va_t, te, k, grid=GRID, seed=seed)
            else:
                row["own"][f"k={k}"] = evaluate_fewshot(m, te, 0, seed)
        row["own_adaptation"] = "EHO memory" if base.startswith("eho") else "tuned fine-tuning"
        res["bases"][base] = row
        print(base, json.dumps({a: {kk: (round(v["scalars_MAE"], 4), round(v["fields_L2rel"], 4)) for kk, v in row[a].items()}
                                for a in ("bayes", "own")}), row["abstention_k=2"], round(row["fields_temperature"], 3), flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/system_{name}{ETQ}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
