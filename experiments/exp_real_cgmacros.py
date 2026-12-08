"""Real patients (v0.12, EXPLORATORY): meal responses of CGMacros, outside the confirmatory analysis.

Data: scripts/prepare_cgmacros.py (45 adults, 941 meals with a clean 4-h CGM window). They are not in this
repository; EHO_CGMACROS points to the folder with cgmacros_{healthy,prediabetes,t2d}.pt.

A. Adaptation (H1 on real patients). 5-fold cross-validation BY PARTICIPANT: the base predictor is trained on the
   meals of 4/5 of the participants. On each held-out participant, in time order, the FIRST k = 0, 2, 5 meals are
   the context and the meals from index 5 on are the queries: the same queries for every k and every method,
   each meal weighted once (v0.12.2; before, the context was k random meals, which could be later than the
   query, and the base and fine-tuning were averaged per fold on their own random splits). Compared:
     population mean        mean response of the training participants (ignores the patient)
     patient mean           mean of the patient's own k context meals (what a clinician would do by hand)
     base predictor         the trained operator, without the patient's meals
     residual offset        base + mean residual of the k context meals (v0.12.2)
     tuned fine-tuning      gradient steps on the k meals; v0.12.3: grid (0-100 steps, 3 learning rates) chosen
                            on training participants HELD OUT from an auxiliary base trained on the others
                            (nested), with the same chronological protocol (before: chosen on participants the
                            base had been trained on, and without the 0-step option)
     last meal              v0.12.3: the most recent context meal (model-free baseline)
     Bayesian memory        low-rank memory, closed form, with its 95 % interval (coverage per output);
                            also with the "curve" observation model (v0.12.2, no double counting)
   Theory check (v0.12.2, docs/THEORY.md §2.5): for every pair of the first 5 meals as k = 2 context, the
   expected gain Δ = tr[J*(I − Σ_C)J*ᵀ] is compared with the realized reduction of squared error on the queries.
   Errors in clinical units: mmol/L for 2-h glucose, mmol/L x h for the 0-2 h iAUC; relative L2 of the curve.
B. Out of distribution. Trained on participants without diabetes and with prediabetes only; per-patient
   surprise of their first k = 2 meals under the memory's predictive distribution (k = 0). AUROC for telling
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
from eho.domains.base import subset
from eho.baselines import auroc
from eho.operators import create_operator, fit_operator
from eho.bayes_memory import fit_bayes_field_memory, predict_bayes_fields, base_features_tokens
from eho.model import sample_losses
from eho import to_device

SRC = os.environ.get("EHO_CGMACROS")      # folder written by scripts/prepare_cgmacros.py (outside the repo)
BASES = os.environ.get("EHO_BASES", "fno,mlp_per_point").split(",")
KS = (0, 2, 5)
FOLDS = 5
# v0.12.3: wider grid that includes "do not adapt" (0 steps) and longer runs (review: the 2x2 grid sat at its edge)
GRID = [dict(steps=0, lr=0.0)] + [dict(steps=st, lr=lr) for st in (10, 30, 100) for lr in (3e-4, 1e-3, 3e-3)]
Q0 = 5                     # v0.12.2: queries = meals from index 5 on (time order), common to every k and method
TOL = torch.tensor([1.23, 1.00])   # preregistered glucose tolerances (2-h glucose, iAUC): only to weight the grid
OBSERVATIONS = tuple(os.environ.get("EHO_OBSERVATIONS", "independent,curve").split(","))
if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))


def load_all():
    if not SRC:
        sys.exit("Set EHO_CGMACROS to the folder written by scripts/prepare_cgmacros.py (see README, Real data).")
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


def chrono(ds, e):
    """Indices of participant e's meals in time order (prepare_cgmacros.py writes them chronologically)."""
    return torch.nonzero(ds["episode"] == e).flatten()


def finetune_copy(m, ctx, steps, lr):
    """Per-patient fine-tuning of a copy of the base on its k context meals (as eho.baselines.finetune_fewshot)."""
    import copy
    mc = copy.deepcopy(m)
    if ctx is not None and steps > 0:
        opt = torch.optim.Adam(mc.parameters(), lr=lr)
        cb = to_device(ctx, mc.device)
        mc.train()
        for _ in range(steps):
            out = mc(cb)
            loss = sample_losses(out["fields"], out["scalars"], cb).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    mc.eval()
    return mc


def choose_finetune(m, val, k):
    """Grid chosen on validation participants with the SAME chronological protocol (context = first k meals,
    queries = meals from index Q0 on)."""
    best, best_err = None, float("inf")
    for h in GRID:
        S, F = [], []
        for e in val["episode"].unique():
            ix = chrono(val, e)
            mc = finetune_copy(m, subset(val, ix[:k]), h["steps"], h["lr"])
            q = subset(val, ix[Q0:])
            with torch.no_grad():
                o = mc(q)
            es, ef = errors(o["scalars"], o["fields"], q)
            S.append((es / TOL).mean(-1)); F.append(ef)
        err = float(torch.cat(S).mean() + torch.cat(F).mean())
        if err < best_err:
            best, best_err = h, err
    return best


def memory_posterior(mb, R, idx, observation):
    """Posterior of the field memory with the context rows idx (precomputed features R of one participant)."""
    if idx.numel() == 0:
        return mb.posterior_fields(R["J"][:0], R["e"][:0])
    return mb.posterior_fields(R["J"][idx], R["e"][idx], R["Jf"][idx], R["ef"][idx], observation=observation)


def adaptation(ds, dom, base, epochs, seed):
    """v0.12.2 (review): every method is evaluated on the SAME query meals of each held-out participant, the
    meals from index Q0 on (in time order), and the context is the FIRST k meals (never a later meal).
    The base and the tuned fine-tuning are evaluated per meal on those same queries, like the others."""
    eps = ds["episode"].unique()
    g = torch.Generator().manual_seed(seed)
    folds = eps[torch.randperm(eps.numel(), generator=g)].chunk(FOLDS)
    acc = {}                                                      # method -> k -> per-meal errors
    design = []                                                   # Δ(x*, C) vs realized gain (k = 2 pairs)
    hyper = {}
    current = [None]

    per_participant = {}                                          # (method, k) -> participant -> mean 2-h error

    def add(method, k, es, ef, cov=None):
        a = acc.setdefault(method, {}).setdefault(k, {"s": [], "f": [], "cov": []})
        a["s"].append(es); a["f"].append(ef)
        per_participant.setdefault(f"{method}|k={k}", {})[int(current[0])] = float(es[:, 0].mean())
        if cov is not None:
            a["cov"].append(cov)

    for i, test_eps in enumerate(folds):
        train_eps = eps[~torch.isin(eps, test_eps)]
        tr_all = by_episodes(ds, train_eps)
        ntr = train_eps.numel()
        # v0.12.3: nested choice of the fine-tuning grid. An auxiliary base is trained on the training participants
        # minus an inner validation set; the grid is chosen on that inner set (people the auxiliary base never saw)
        # and then applied to the base trained on all training participants. The test participants are not used.
        inner = train_eps[: max(4, ntr // 5)]
        va_t = by_episodes(ds, inner)
        m_aux = train_base(base, dom, by_episodes(ds, train_eps[max(4, ntr // 5):]), epochs, seed + i + 1000)
        te = by_episodes(ds, test_eps)
        m = train_base(base, dom, tr_all, epochs, seed + i)
        mbs = {obs: fit_bayes_field_memory([m], tr_all, r=4, steps=400, seed=seed + i, observation=obs)
               for obs in OBSERVATIONS}
        pop_s, pop_f = tr_all["scalars"].mean(0), tr_all["fields"].mean(0)
        best = {k: choose_finetune(m_aux, va_t, k) for k in KS if k}
        hyper[f"fold{i}"] = {f"k={k}": h for k, h in best.items()}
        for e in te["episode"].unique():
            current[0] = int(e)
            ix = chrono(te, e)
            if ix.numel() <= Q0:                 # v0.12.2: no query meal left after the first Q0 (none in CGMacros)
                continue
            p = subset(te, ix)
            qi = torch.arange(Q0, ix.numel())
            q = subset(p, qi)
            n = qi.numel()
            with torch.no_grad():
                ob = m(q)
            es_b, ef_b = errors(ob["scalars"], ob["fields"], q)
            Rs = {}
            for obs, mb in mbs.items():
                mu, ft, muf, tok = base_features_tokens([m], p)
                Rs[obs] = {"J": mb.J(ft), "Jf": mb.Jf(tok), "e": (p["scalars"].float() - mu) / mb.y_scale,
                           "ef": (p["fields"].float() - muf) / mb.f_scale, "mu": mu, "muf": muf}
            for k in KS:
                ci = torch.arange(k)
                c = subset(p, ci) if k else None
                add("base", k, es_b, ef_b)
                es, ef = errors(pop_s.expand(n, -1), pop_f.expand(n, -1, -1), q)
                add("population_mean", k, es, ef)
                for obs, mb in mbs.items():
                    R = Rs[obs]
                    with torch.no_grad():
                        mm, S = memory_posterior(mb, R, ci, obs)
                        mean, var = mb.predictive(R["J"][qi], mm, S)
                        meanf, _ = mb.predictive_fields(R["Jf"][qi], mm, S)
                    ps, sd = R["mu"][qi] + mean * mb.y_scale, var.sqrt() * mb.y_scale
                    es, ef = errors(ps, R["muf"][qi] + meanf * mb.f_scale, q)
                    name = "bayesian_memory" if obs == "independent" else f"bayesian_memory_{obs}"
                    add(name, k, es, ef, (es <= 1.96 * sd).float())
                if k:
                    es, ef = errors(c["scalars"].mean(0).expand(n, -1), c["fields"].mean(0).expand(n, -1, -1), q)
                    add("patient_mean", k, es, ef)
                    es, ef = errors(c["scalars"][-1].expand(n, -1), c["fields"][-1].expand(n, -1, -1), q)
                    add("last_meal", k, es, ef)
                    with torch.no_grad():                          # base + mean residual of the k context meals
                        oc = m(c)
                    off_s = (c["scalars"] - oc["scalars"]).mean(0)
                    off_f = (c["fields"] - oc["fields"]).mean(0)
                    es, ef = errors(ob["scalars"] + off_s, ob["fields"] + off_f, q)
                    add("residual_offset", k, es, ef)
                    mc = finetune_copy(m, c, best[k]["steps"], best[k]["lr"])
                    with torch.no_grad():
                        of = mc(q)
                    es, ef = errors(of["scalars"], of["fields"], q)
                    add("tuned_finetune", k, es, ef)
            # theory check (docs/THEORY.md §2.5): every pair of the first Q0 meals as a k = 2 context
            for obs, mb in mbs.items():
                R = Rs[obs]
                eb = R["e"][qi]                                   # scaled residuals of the base on the queries
                for a in range(Q0):
                    for b in range(a + 1, Q0):
                        ci = torch.tensor([a, b])
                        with torch.no_grad():
                            mm, S = memory_posterior(mb, R, ci, obs)
                            dlt = mb.expected_gain(R["J"][qi], S)
                            mean, _ = mb.predictive(R["J"][qi], mm, S)
                        off = (R["e"][ci]).mean(0)                  # residual offset, same scaled units
                        design.append({"fold": i, "participant": int(e), "observation": obs, "pair": [a, b],
                                       "delta_pred": float(dlt.mean()),
                                       "gain_memory": float(((eb ** 2).sum(-1) - ((eb - mean) ** 2).sum(-1)).mean()),
                                       "gain_offset": float(((eb ** 2).sum(-1) - ((eb - off) ** 2).sum(-1)).mean())})
        print(f"  fold {i + 1}/{FOLDS} done", flush=True)
    out = {}
    for method, per_k in acc.items():
        out[method] = {}
        for k, a in per_k.items():
            S, F = torch.cat(a["s"]), torch.cat(a["f"])
            row = {"MAE_2h_glucose": float(S[:, 0].mean()), "MAE_iAUC": float(S[:, 1].mean()),
                   "scalars_MAE": float(S.mean()), "fields_L2rel": float(F.mean()), "n_meals": int(S.shape[0])}
            if a["cov"]:
                C = torch.cat(a["cov"])
                row["coverage_95_2h"], row["coverage_95_iAUC"] = float(C[:, 0].mean()), float(C[:, 1].mean())
            out[method][f"k={k}"] = row
    return out, design, hyper, per_participant


def paired_participants(pp, ref="bayesian_memory", B=5000, seed=0):
    """v0.12.3: paired comparison over PARTICIPANTS (not seeds) of the 2-h glucose error: for each comparator and k,
    mean difference (comparator − memory, positive = memory better), percentile bootstrap 95 % CI over the
    participants and the number of participants for whom the memory is better. Aggregates only."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for key, vals in pp.items():
        method, k = key.split("|")
        if method == ref or f"{ref}|{k}" not in pp or k == "k=0" and method != "base":
            continue
        mem = pp[f"{ref}|{k}"]
        ids = sorted(set(vals) & set(mem))
        d = torch.tensor([vals[i] - mem[i] for i in ids], dtype=torch.float64)
        bs = d[torch.randint(0, d.numel(), (B, d.numel()), generator=g)].mean(1)
        out[f"{method}|{k}"] = {"n_participants": d.numel(), "mean_difference": float(d.mean()),
                                "ci95": [float(bs.quantile(0.025)), float(bs.quantile(0.975))],
                                "memory_better": int((d > 0).sum())}
    return out


def design_summary(design):
    """Spearman correlation between Δ and the realized gain: pooled over (participant, pair) and within
    participant (mean over participants); and mean Δ vs mean realized gain (calibration of Δ)."""
    from scipy.stats import spearmanr
    res = {}
    for obs in OBSERVATIONS:
        rows = [d for d in design if d["observation"] == obs]
        if not rows:
            continue
        D = torch.tensor([d["delta_pred"] for d in rows]); G = torch.tensor([d["gain_memory"] for d in rows])
        O = torch.tensor([d["gain_offset"] for d in rows])
        within = []
        for p in sorted({(d["fold"], d["participant"]) for d in rows}):
            ii = [j for j, d in enumerate(rows) if (d["fold"], d["participant"]) == p]
            r = spearmanr(D[ii].numpy(), G[ii].numpy()).statistic
            if r == r:
                within.append(float(r))
        res[obs] = {"n_contexts": len(rows), "spearman_pooled": float(spearmanr(D.numpy(), G.numpy()).statistic),
                    "spearman_within_participant_mean": sum(within) / max(len(within), 1),
                    "mean_delta_pred": float(D.mean()), "mean_gain_memory": float(G.mean()),
                    "mean_gain_offset": float(O.mean()),
                    "frac_memory_beats_offset": float((G > O).float().mean())}
    return res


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
            ix = chrono(ds, e)
            ctx = subset(ds, ix[:k])                     # v0.12.2: the FIRST k meals (was: k random meals)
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
        ad, design, hyper, pp = adaptation(ds, dom, base, epochs, seed)
        # per-participant errors stay OUTSIDE the repository (derived real data, PhysioNet terms): runs/ is ignored
        ppdir = os.path.join(os.path.dirname(RES), "runs", "cgmacros_participants")
        os.makedirs(ppdir, exist_ok=True)
        json.dump(pp, open(os.path.join(ppdir, f"{base}_s{seed}.json"), "w"))
        res["bases"][base] = {"adaptation": ad, "design_check": design_summary(design),
                              "paired_over_participants": paired_participants(pp),
                              "finetune_hyperparameters": hyper,
                              "out_of_distribution": out_of_distribution(ds, dom, base, epochs, seed)}
        print(base, json.dumps({mth: {k: round(v.get("scalars_MAE", float("nan")), 3) for k, v in row.items()}
                                for mth, row in res["bases"][base]["adaptation"].items()}),
              res["bases"][base]["out_of_distribution"]["auroc_t2d_vs_known"], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    # v0.12.3: new name (nested fine-tuning grid, last-meal baseline, paired comparison over participants);
    # the v0.12.2 files stay as they were
    json.dump(res, open(f"{RES}/real_cgmacros_v0123_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
