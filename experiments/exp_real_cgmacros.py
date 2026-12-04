"""Real patients (v0.12, EXPLORATORY): meal responses of CGMacros, outside the confirmatory analysis.

Data: scripts/prepare_cgmacros.py (45 adults, 941 meals with a clean 4-h CGM window). They are not in this
repository; EHO_CGMACROS points to the folder with cgmacros_{healthy,prediabetes,t2d}.pt.

A. Adaptation (H1 on real patients). 5-fold cross-validation BY PARTICIPANT: the base predictor is trained on the
   meals of 4/5 of the participants, and on each held-out participant k = 0, 2, 5 of their meals are given as
   context and the rest are predicted. Compared with the same k:
     population mean        mean response of the training participants (ignores the patient)
     patient mean           mean of the patient's own k context meals (what a clinician would do by hand)
     base predictor         the trained operator, without the patient's meals
     tuned fine-tuning      gradient steps on the k meals (grid chosen on training participants)
     Bayesian memory        low-rank memory, closed form, with its 95 % interval
   Errors in clinical units: mmol/L for 2-h glucose, mmol/L x h for the 0-2 h iAUC; relative L2 of the curve.
B. Out of distribution. Trained on participants without diabetes and with prediabetes only; per-patient
   surprise of their k = 2 context meals under the memory's predictive distribution (k = 0). AUROC for telling
   the held-out participants with T2D from held-out participants of the training groups.
The certificate (H2) is not computed: 45 participants cannot calibrate risk 0.10 (see the addendum).

    EHO_CGMACROS=/path/derived/cgmacros PYTHONPATH=. python3 experiments/exp_real_cgmacros.py 0 [epochs]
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
from eho.baselines import tuned_finetune, auroc
from eho.operators import create_operator, fit_operator
from eho.bayes_memory import fit_bayes_field_memory, predict_bayes_fields
from eho.train_central import evaluate_fewshot

SRC = os.environ.get("EHO_CGMACROS", "/scratch/home/dperez/GPIB/T2D/data/derived/cgmacros")
BASES = os.environ.get("EHO_BASES", "fno,mlp_per_point").split(",")
KS = (0, 2, 5)
FOLDS = 5
GRID = [dict(steps=st, lr=lr, mode="everything") for st in (10, 30) for lr in (1e-3, 3e-3)]
if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))


def load_all():
    parts = []
    for g, reg in enumerate(("healthy", "prediabetes", "t2d")):
        d = torch.load(f"{SRC}/cgmacros_{reg}.pt", weights_only=True)
        d.pop("meta", None)
        d["group"] = torch.full_like(d["episode"], g)
        parts.append(d)
    return concat(*parts)


def by_episodes(ds, eps):
    return subset(ds, torch.nonzero(torch.isin(ds["episode"], eps)).flatten())


def errors(pred_s, pred_f, q):
    rel = torch.linalg.vector_norm(pred_f - q["fields"], dim=(1, 2)) / \
        torch.linalg.vector_norm(q["fields"], dim=(1, 2)).clamp(min=1e-6)
    return (pred_s - q["scalars"]).abs(), rel


def train_base(base, dom, tr, epochs, seed):
    torch.manual_seed(seed)
    m = create_operator(base, dom, example=tr)
    fit_operator(m, tr, epochs=epochs)
    m.eval()
    return m


def adaptation(ds, dom, base, epochs, seed):
    eps = ds["episode"].unique()
    g = torch.Generator().manual_seed(seed)
    folds = eps[torch.randperm(eps.numel(), generator=g)].chunk(FOLDS)
    acc = {}                                                      # method -> k -> list of per-meal errors

    def add(method, k, es, ef, cov=None):
        a = acc.setdefault(method, {}).setdefault(k, {"s": [], "f": [], "cov": []})
        a["s"].append(es); a["f"].append(ef)
        if cov is not None:
            a["cov"].append(cov)

    for i, test_eps in enumerate(folds):
        train_eps = eps[~torch.isin(eps, test_eps)]
        tr_all = by_episodes(ds, train_eps)
        ntr = train_eps.numel()
        va_t = by_episodes(ds, train_eps[: max(4, ntr // 5)])       # for the fine-tuning grid (training people)
        te = by_episodes(ds, test_eps)
        m = train_base(base, dom, tr_all, epochs, seed + i)
        mb = fit_bayes_field_memory([m], tr_all, r=4, steps=400, seed=seed + i)
        pop_s, pop_f = tr_all["scalars"].mean(0), tr_all["fields"].mean(0)
        for k in KS:
            ctx_idx, qry_idx = split_episodes(te, k, seed + i)
            for e in te["episode"].unique():
                q = subset(te, qry_idx[te["episode"][qry_idx] == e])
                if q["scalars"].shape[0] == 0:
                    continue
                c = subset(te, ctx_idx[te["episode"][ctx_idx] == e]) if k else None
                r = predict_bayes_fields(mb, [m], q, c)
                es, ef = errors(r["scalars"], r["fields"], q)
                add("bayesian_memory", k, es, ef, (es <= 1.96 * r["std"]).float())
                n = q["scalars"].shape[0]
                es, ef = errors(pop_s.expand(n, -1), pop_f.expand(n, -1, -1), q)
                add("population_mean", k, es, ef)
                if k:
                    es, ef = errors(c["scalars"].mean(0).expand(n, -1), c["fields"].mean(0).expand(n, -1, -1), q)
                    add("patient_mean", k, es, ef)
        for k in KS:                                              # base and fine-tuning (their own evaluation)
            r = evaluate_fewshot(m, te, 0, seed + i) if k == 0 else tuned_finetune(None, m, va_t, te, k, grid=GRID, seed=seed + i)
            acc.setdefault("base" if k == 0 else "tuned_finetune", {}).setdefault(k, {"summary": []})["summary"].append(r)
        print(f"  fold {i + 1}/{FOLDS} done", flush=True)
    out = {}
    for method, per_k in acc.items():
        out[method] = {}
        for k, a in per_k.items():
            if "summary" in a:
                out[method][f"k={k}"] = {key: float(sum(x[key] for x in a["summary"]) / len(a["summary"]))
                                         for key in a["summary"][0] if isinstance(a["summary"][0][key], (int, float))}
                continue
            S, F = torch.cat(a["s"]), torch.cat(a["f"])
            row = {"MAE_2h_glucose": float(S[:, 0].mean()), "MAE_iAUC": float(S[:, 1].mean()),
                   "scalars_MAE": float(S.mean()), "fields_L2rel": float(F.mean()), "n_meals": int(S.shape[0])}
            if a["cov"]:
                row["coverage_95"] = float(torch.cat(a["cov"]).mean())
            out[method][f"k={k}"] = row
    return out


def out_of_distribution(ds, dom, base, epochs, seed, k=2):
    """Train on groups 0-1 (no diabetes, prediabetes); held-out 1/5 of them vs all T2D participants."""
    known_eps = ds["episode"][ds["group"] < 2].unique()
    t2d_eps = ds["episode"][ds["group"] == 2].unique()
    g = torch.Generator().manual_seed(seed)
    perm = known_eps[torch.randperm(known_eps.numel(), generator=g)]
    n_ref = max(3, known_eps.numel() // 5)
    held, calib, train_eps = perm[:n_ref], perm[n_ref:2 * n_ref], perm[2 * n_ref:]
    tr = by_episodes(ds, train_eps)
    m = train_base(base, dom, tr, epochs, seed)
    mb = fit_bayes_field_memory([m], tr, r=4, steps=400, seed=seed)

    def surprise(eps):
        out = []
        for e in eps.tolist():
            p = by_episodes(ds, torch.tensor([e]))
            ctx = subset(p, torch.randperm(p["scalars"].shape[0], generator=g)[:k])
            r = predict_bayes_fields(mb, [m], ctx, None)
            out.append(float((((r["scalars"] - ctx["scalars"]) / r["std"].clamp(min=1e-6)) ** 2).mean()))
        return torch.tensor(out)

    s_cal, s_known, s_t2d = surprise(calib), surprise(held), surprise(t2d_eps)
    pval = lambda s: (1 + (s_cal.unsqueeze(0) >= s.unsqueeze(1)).sum(1)) / (1 + s_cal.numel())
    return {"n_train": int(train_eps.numel()), "n_calibration": int(calib.numel()), "n_known_held_out": int(held.numel()),
            "n_t2d": int(t2d_eps.numel()), "auroc_t2d_vs_known": auroc(s_known, s_t2d),
            # with fewer than 9 calibration patients no p-value can reach 0.1: the alarm rate is not reported
            "alarm_rate_alpha_0.1": None if s_cal.numel() < 9 else
            {"known": float((pval(s_known) <= 0.1).float().mean()), "t2d": float((pval(s_t2d) <= 0.1).float().mean())}}


def main():
    seed = int(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    t0 = time.time()
    ds = load_all()
    dom = create_domain("glucose")                    # same token/condition format as the simulator
    res = {"data": "CGMacros 1.0.0 (exploratory)", "seed": seed, "epochs": epochs,
           "participants": int(ds["episode"].unique().numel()), "meals": int(ds["episode"].numel()), "bases": {}}
    for base in BASES:
        res["bases"][base] = {"adaptation": adaptation(ds, dom, base, epochs, seed),
                              "out_of_distribution": out_of_distribution(ds, dom, base, epochs, seed)}
        print(base, json.dumps({mth: {k: round(v.get("scalars_MAE", float("nan")), 3) for k, v in row.items()}
                                for mth, row in res["bases"][base]["adaptation"].items()}),
              res["bases"][base]["out_of_distribution"]["auroc_t2d_vs_known"], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/real_cgmacros_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
