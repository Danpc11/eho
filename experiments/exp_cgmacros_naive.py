"""Model-free baselines on CGMacros with the chronological protocol of exp_real_cgmacros.py (exploratory, v0.12.2).

Same queries (each participant's meals from index Q0 = 5 on, in time order) and the same context (the first k meals).
Baselines that need no model, so no seed and no cross-validation: the patient's own mean of the k context meals
(a check against exp_real_cgmacros.py) and the last observed meal (the most recent context meal). Writes only
aggregate errors to results/cgmacros_naive_baselines.json.

    PYTHONPATH=. python experiments/exp_cgmacros_naive.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_real_cgmacros import KS, Q0, chrono, load_all  # noqa: E402
from eho.domains.base import subset  # noqa: E402
from eho.provenance import provenance, results_dir  # noqa: E402


def main():
    ds = load_all()
    acc = {}
    n_meals, n_part = 0, 0
    for e in ds["episode"].unique():
        ix = chrono(ds, e)
        if ix.numel() <= Q0:
            continue
        p = subset(ds, ix)
        q = subset(p, torch.arange(Q0, ix.numel()))
        n_part += 1
        n_meals += q["scalars"].shape[0]
        for k in (k for k in KS if k):
            c = subset(p, torch.arange(k))
            for name, pred in (("patient_mean", c["scalars"].float().mean(0)), ("last_meal", c["scalars"].float()[-1])):
                err = (pred - q["scalars"].float()).abs()
                acc.setdefault(name, {}).setdefault(f"k={k}", []).append(err)
    out = {"data": "CGMacros 1.0.0 (exploratory)", "participants": n_part, "query_meals": n_meals, "Q0": Q0,
           "baselines": {}}
    for name, d in acc.items():
        out["baselines"][name] = {}
        for k, errs in d.items():
            E = torch.cat(errs)
            out["baselines"][name][k] = {"MAE_2h_glucose": float(E[:, 0].mean()), "MAE_iAUC": float(E[:, 1].mean())}
    out["provenance"] = provenance()
    path = os.path.join(results_dir(), "cgmacros_naive_baselines.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out["baselines"], indent=1), out["participants"], out["query_meals"])


if __name__ == "__main__":
    main()
