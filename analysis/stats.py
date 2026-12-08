"""Summarizes the JSON files in results/ with the statistics the plan asks for: mean, bootstrap 95 % CI
across seeds and paired (per-seed) Wilcoxon test against the reference baseline.

    python3 analysis/stats.py            # prints Markdown tables
    python3 analysis/stats.py --dir runs/v0.10.2     # one grid campaign

v0.10.2: also summarizes baselines, Bayesian memory, abstention, collective prediction and efficiency, and
applies the non-inferiority test with the preregistration margin (needs 5 or more paired seeds).
"""
import argparse
import os
import glob
import json
import re
from collections import defaultdict

import numpy as np


DIR = os.environ.get("EHO_RESULTS", "results")


def ic_bootstrap(x, n=5000, level=0.95, seed=0):
    x = np.asarray(x, float)
    if x.size < 2:
        return float(x.mean()) if x.size else float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, x.size)).mean(1)
    return float(x.mean()), float(np.quantile(m, (1 - level) / 2)), float(np.quantile(m, 1 - (1 - level) / 2))


def wilcoxon(a, b):
    """Two-sided paired Wilcoxon p-value (scipy); nan if there are fewer than 5 pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 5 or np.allclose(a, b):
        return float("nan")
    from scipy.stats import wilcoxon as w
    return float(w(a, b).pvalue)


def non_inferiority(new_data, reference, margin, level=0.95, method="t"):
    """Per-seed paired NON-INFERIORITY test (lower is better). Δ_s = new_s - reference_s.

    new_data and reference: dicts {seed: value} (recommended: the pairing is explicit) or
    vectors of the same length and in the same seed order. Only the seeds present in both
    are used. The margin (maximum acceptable deterioration) must be set BEFORE seeing the data.
    Non-inferiority is declared if the one-sided upper limit of the mean of Δ is < margin.
      method="t": paired Student t interval (assumes Δ approximately normal; with few seeds it is
                  more reliable than the percentile bootstrap, which undercovers).
      method="bootstrap": percentile; use it with many seeds.
    What it shows: that the new one is not worse than the reference by more than the margin. It does NOT
    show equivalence (that needs two one-sided tests, TOST, with a margin on both sides).
    v0.9.7: previously the pairing was not checked and NumPy broadcast a single value against five."""
    if isinstance(new_data, dict) != isinstance(reference, dict):
        raise ValueError("non_inferiority: pass two dicts {seed: value} or two vectors")
    if isinstance(new_data, dict):
        seeds = sorted(set(new_data) & set(reference))
        x = np.array([new_data[s] for s in seeds], dtype=float)
        y = np.array([reference[s] for s in seeds], dtype=float)
    else:
        x, y = np.asarray(new_data, dtype=float), np.asarray(reference, dtype=float)
        seeds = list(range(x.size))
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("non_inferiority: one-dimensional vectors are required")
        if x.shape != y.shape:
            raise ValueError(f"non_inferiority: unpaired seeds ({x.size} vs {y.size})")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("non_inferiority: there are non-finite results")
    if not (np.isfinite(margin) and margin > 0):
        raise ValueError("non_inferiority: the margin must be finite and positive")
    d = x - y
    base = {"n": int(d.size), "seeds": seeds, "mean_delta": float(d.mean()) if d.size else float("nan"),
            "margin": margin, "method": method}
    if d.size < 5:
        return {**base, "upper_limit": float("nan"), "no_inferior": None,
                "note": "at least 5 paired seeds are needed"}
    if method == "t":
        from scipy.stats import t
        sup = float(d.mean() + t.ppf(level, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size))
    elif method == "bootstrap":
        sup = float(np.quantile(np.random.default_rng(0).choice(d, (10000, d.size)).mean(1), level))
    else:
        raise ValueError("method must be 't' or 'bootstrap'")
    return {**base, "upper_limit": sup, "no_inferior": bool(sup < margin)}


def fmt(m, lo, hi, d=3):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(lo) else f"{m:.{d}f}"


def load(pattern):
    out = defaultdict(dict)
    for f in glob.glob(pattern):
        mt = re.search(r"_([a-z0-9]+)_s(\d+)\.json$", f)
        if mt:
            out[mt.group(1)][int(mt.group(2))] = json.load(open(f))
    return out


def novelty():
    data = load(DIR + "/novelty_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        dets = list(per_seed[seeds[0]]["detectors"])
        print(f"\n### Novelty — {dom} ({len(seeds)} seeds): mean AUROC [95 % CI]\n")
        print("| Detector | Visible shift | Hidden shift |\n| --- | --- | --- |")
        for d in dets:
            cel = []
            for sh in ("visible", "hidden"):
                x = [per_seed[s]["detectors"][d][sh]["auroc"] for s in seeds]
                cel.append(fmt(*ic_bootstrap(x), d=2))
            print(f"| {d} | {cel[0]} | {cel[1]} |")


def budget(ref="random"):
    data = load(DIR + "/budget_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        strat = list(per_seed[seeds[0]]["strategies"])
        print(f"\n### What to simulate — {dom} ({len(seeds)} seeds): final error on the new\n")
        print(f"| Strategy | Simulations | Scalars, new | Fields, new | Scalars, known | p vs {ref} |")
        print("| --- | --- | --- | --- | --- | --- |")
        end = lambda e, k: [per_seed[s]["strategies"][e][-1][k] for s in seeds]
        for e in strat:
            p = wilcoxon(end(e, "new_scalars"), end(ref, "new_scalars")) if e != ref else float("nan")
            print(f"| {e} | {np.mean(end(e, 'accumulated')):.1f} | {fmt(*ic_bootstrap(end(e, 'new_scalars')))} | "
                  f"{fmt(*ic_bootstrap(end(e, 'new_fields')))} | {fmt(*ic_bootstrap(end(e, 'known_scalars')))} | "
                  f"{p:.3g} |")
        for k, txt in (("a_same_sims", "vs greedy with the same simulations"),
                       ("stopping_loss", "vs greedy with the full budget")):
            arr = [per_seed[s]["colony_stopped"][k] for s in seeds if "colony_stopped" in per_seed[s]]
            if arr:
                print(f"\nColony, error on the new {txt}: {fmt(*ic_bootstrap(arr), d=4)}")


def few_shot():
    data = load(DIR + "/few_shot_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        vars_ = list(per_seed[seeds[0]]["variants"])
        print(f"\n### Few-shot — {dom} ({len(seeds)} seeds): scalar error\n")
        print("| Variant | k = 1 | k = 2 | k = 5 |\n| --- | --- | --- | --- |")
        for v in vars_:
            cel = []
            for k in (1, 2, 5):
                x = [per_seed[s]["variants"][v][f"k={k}"]["scalars_MAE"] for s in seeds
                     if v in per_seed[s]["variants"]]
                cel.append(fmt(*ic_bootstrap(x), d=4))
            print(f"| {v} | {' | '.join(cel)} |")
        E = lambda v, k: {s: per_seed[s]["variants"][v][f"k={k}"]["scalars_MAE"] for s in seeds
                          if v in per_seed[s]["variants"]}
        if "tuned_finetune" in vars_:
            for v in vars_:
                if v.startswith("memory_") and v != "memory_none":
                    print(f"\n{v} vs tuned fine-tuning, k = 2: {phrase_ni(E(v, 2), E('tuned_finetune', 2))}")


def preregistered_margin():
    """Relative margin and level of the non-inferiority test, from the preregistration (0.10 and 0.95 if missing)."""
    try:
        import sys
        sys.path.insert(0, ".")
        from eho.preregistration import load as pre
        ni = pre().get("non_inferiority", {})
        return float(ni.get("relative_margin", 0.10)), float(ni.get("level", 0.95)), ni.get("method", "t")
    except Exception:
        return 0.10, 0.95, "t"


def phrase_ni(new_data, reference):
    """Non-inferiority result with the preregistered margin (relative to the mean error of the reference)."""
    rel, level, method = preregistered_margin()
    common = sorted(set(new_data) & set(reference))
    if not common:
        return "no paired seeds"
    margin = rel * float(np.mean([reference[s] for s in common]))
    if not margin > 0:
        return "zero margin"
    r = non_inferiority(new_data, reference, margin, level=level, method=method)
    if r["no_inferior"] is None:
        return f"Δ = {r['mean_delta']:+.4f}; not evaluable: test with {r['n']} seeds (minimum 5)"
    return (f"Δ = {r['mean_delta']:+.4f}, upper limit {r['upper_limit']:+.4f}, margin {margin:.4f}: "
            + ("NON-INFERIOR" if r["no_inferior"] else "non-inferiority not shown"))


NAMES_LB = {"eho": "EHO (Hopfield core)", "eho_attention_core": "EHO, attention core",
              "eho_shared_attention": "EHO, shared attention", "eho_no_core": "EHO, no core",
              "eho_no_memory": "EHO, no memory", "mlp_per_point": "MLP per point", "fno": "FNO",
              "deeponet": "DeepONet", "transolver": "Transolver"}


def baselines():
    """Model table (v0.10.2): scalar and field error with k = 0, 2 and 5, and non-inferiority of the EHO."""
    data = load(DIR + "/baselines_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        models = list(per_seed[seeds[0]]["models"])
        print(f"\n### Baselines and core ablation — {dom} ({len(seeds)} seeds)\n")
        print("| Model | Adaptation | Parameters | Scalars k=0 | k=2 | k=5 | Fields k=0 | k=5 | Train (s) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        val = lambda m, k, c: {s: per_seed[s]["models"][m][f"k={k}"][c] for s in seeds
                               if "not_applicable" not in per_seed[s]["models"].get(m, {"not_applicable": 1})}
        for m in models:
            f0 = per_seed[seeds[0]]["models"][m]
            if "not_applicable" in f0:
                print(f"| {NAMES_LB.get(m, m)} | not applicable (no regular mesh) | | | | | | | |")
                continue
            c = lambda k, cl: fmt(*ic_bootstrap(list(val(m, k, cl).values())))
            seg = np.mean([per_seed[s]["models"][m]["training_seconds"] for s in seeds])
            par = f0.get("compact_parameters", f0["parameters"])
            print(f"| {NAMES_LB.get(m, m)} | {f0['adaptation']} | {par:,} | {c(0, 'scalars_MAE')} | "
                  f"{c(2, 'scalars_MAE')} | {c(5, 'scalars_MAE')} | {c(0, 'fields_L2rel')} | "
                  f"{c(5, 'fields_L2rel')} | {seg:.0f} |")
        print("\nNon-inferiority of the EHO (Hopfield core), scalar error with k = 5, preregistration margin:\n")
        for m in models:
            if m != "eho" and val(m, 5, "scalars_MAE"):
                print(f"- vs {NAMES_LB.get(m, m)}: {phrase_ni(val('eho', 5, 'scalars_MAE'), val(m, 5, 'scalars_MAE'))}")


def system():
    """Bayesian memory (scalars and fields) and abstention over several base predictors (v0.10.3)."""
    data = load(DIR + "/system_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        bases = [b for b in per_seed[seeds[0]]["bases"] if "not_applicable" not in per_seed[seeds[0]]["bases"][b]]
        V = lambda b, a, k, c: {s: per_seed[s]["bases"][b][a][f"k={k}"][c] for s in seeds}
        ic = lambda d: fmt(*ic_bootstrap(list(d.values())))
        print(f"\n### Bayesian memory over each predictor — {dom} ({len(seeds)} seeds)\n")
        print("| Base predictor | Scalars: no measurements | own k=2 | Bayesian k=2 | own k=5 | Bayesian k=5 | "
              "Fields: no measurements | own k=5 | Bayesian k=5 | 95 % coverage (k=2) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for b in bases:
            e, f = "scalars_MAE", "fields_L2rel"
            print(f"| {NAMES_LB.get(b, b)} | {ic(V(b, 'bayes', 0, e))} | {ic(V(b, 'own', 2, e))} | "
                  f"{ic(V(b, 'bayes', 2, e))} | {ic(V(b, 'own', 5, e))} | {ic(V(b, 'bayes', 5, e))} | {ic(V(b, 'bayes', 0, f))} | "
                  f"{ic(V(b, 'own', 5, f))} | {ic(V(b, 'bayes', 5, f))} | "
                  f"{np.mean(list(V(b, 'bayes', 2, 'coverage_95').values())):.2f} |")
        print("\nOwn: memory readout in the EHO; tuned fine-tuning in the others.\n")
        print("| Base predictor | Fail (k=2) | Failure AUROC of the SD | Fail in the safest half |")
        print("| --- | --- | --- | --- |")
        for b in bases:
            A = lambda c: [per_seed[s]["bases"][b]["abstention_k=2"][c] for s in seeds]
            print(f"| {NAMES_LB.get(b, b)} | {np.mean(A('failure_rate')):.3f} | {fmt(*ic_bootstrap([x for x in A('failure_auroc') if x == x]), d=2)} | "
                  f"{np.mean(A('failure_in_safest_half')):.3f} |")
        print()
        for b in bases:        # v0.12.2: H1 is preregistered at k = 2 (it was tested at k = 5 here)
            print(f"- {NAMES_LB.get(b, b)}, Bayesian vs own, scalars k = 2 (H1): "
                  f"{phrase_ni(V(b, 'bayes', 2, 'scalars_MAE'), V(b, 'own', 2, 'scalars_MAE'))}; k = 5 (secondary): "
                  f"{phrase_ni(V(b, 'bayes', 5, 'scalars_MAE'), V(b, 'own', 5, 'scalars_MAE'))}")


def h1_sensitivity(write=True):
    """v0.12.3, post hoc sensitivity analysis of H1 (not preregistered). Some neural-operator bases failed to train
    on some seeds (unadapted error several times that of the other seeds), and an adaptation that can repair a bad
    base then wins by default. Rule, fixed before looking at the result of the test: a seed is excluded for a base
    if its unadapted error (k = 0) exceeds twice the median unadapted error of the default ensemble base ("eho") in
    that domain over the confirmatory seeds. The preregistered test is then repeated on the remaining seeds (margin
    = 10 % of the mean reference error over those seeds; at least 5 seeds needed)."""
    data = load(DIR + "/system_*_s*.json")
    out = {}
    print("\n### H1 sensitivity: seeds whose base failed to train excluded (post hoc)\n")
    print("| Domain | Base | seeds kept | Δ (k=2, % of reference) | upper limit | margin | verdict (all seeds → kept) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        ref0 = np.median([per_seed[s]["bases"]["eho"]["bayes"]["k=0"]["scalars_MAE"] for s in seeds])
        for b, v in per_seed[seeds[0]]["bases"].items():
            if "not_applicable" in v:
                continue
            V = lambda a, k: {s: per_seed[s]["bases"][b][a][f"k={k}"]["scalars_MAE"] for s in seeds}
            z = V("bayes", 0)
            kept = [s for s in seeds if z[s] <= 2 * ref0]
            B, O = V("bayes", 2), V("own", 2)
            verdict = lambda ss: (lambda r: None if r["no_inferior"] is None else
                                  ("better" if r["upper_limit"] < 0 else "non-inferior" if r["no_inferior"] else "not shown"))(
                non_inferiority({s: B[s] for s in ss}, {s: O[s] for s in ss},
                                0.10 * np.mean([O[s] for s in ss]))) if len(ss) >= 5 else "too few seeds"
            r = non_inferiority({s: B[s] for s in kept}, {s: O[s] for s in kept},
                                0.10 * np.mean([O[s] for s in kept])) if len(kept) >= 5 else None
            rel = 100 * np.mean([B[s] - O[s] for s in kept]) / np.mean([O[s] for s in kept])
            out.setdefault(dom, {})[b] = {"seeds_kept": kept, "excluded": [s for s in seeds if s not in kept],
                                          "threshold_unadapted": float(2 * ref0), "relative_delta_pct": float(rel),
                                          "upper_limit": r["upper_limit"] if r else None,
                                          "margin": r["margin"] if r else None,
                                          "verdict_all": verdict(seeds), "verdict_kept": verdict(kept)}
            o = out[dom][b]
            print(f"| {dom} | {NAMES_LB.get(b, b)} | {len(kept)}/{len(seeds)} | {rel:+.1f} | "
                  f"{o['upper_limit'] if o['upper_limit'] is None else round(o['upper_limit'], 4)} | "
                  f"{o['margin'] if o['margin'] is None else round(o['margin'], 4)} | {o['verdict_all']} → {o['verdict_kept']} |")
    if write:
        json.dump(out, open(os.path.join(DIR, "h1_sensitivity.json"), "w"), indent=1)
    return out


def bayes_memory():
    data = load(DIR + "/bayes_memory_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        print(f"\n### Bayesian memory — {dom} ({len(seeds)} seeds): scalar error\n")
        print("| Variant | k = 0 | k = 1 | k = 2 | k = 5 |\n| --- | --- | --- | --- | --- |")
        A = lambda v, k: {s: per_seed[s]["A_few_shot"][v][str(k)] for s in seeds}
        for v in per_seed[seeds[0]]["A_few_shot"]:
            print(f"| {v} | " + " | ".join(fmt(*ic_bootstrap(list(A(v, k).values())), d=4) for k in (0, 1, 2, 5)) + " |")
        cov = [per_seed[s]["A_coverage_95_bayes"]["2"] for s in seeds]
        print(f"\nCoverage of the 95 % interval with k = 2: {fmt(*ic_bootstrap(cov), d=3)}")
        print(f"Bayesian memory vs EHO memory, k = 2: {phrase_ni(A('bayes', 2), A('eho_memory', 2))}")
        print("\n| What to measure | 1 measurement | 2 | 3 |\n| --- | --- | --- | --- |")
        for v, row in per_seed[seeds[0]]["B_what_to_measure"].items():
            print(f"| {v} | " + " | ".join(fmt(*ic_bootstrap([per_seed[s]["B_what_to_measure"][v][k] for s in seeds]), d=4)
                                           for k in row) + " |")


def abstention():
    data = load(DIR + "/abstention_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        failure = [per_seed[s]["test_failure_rate"] for s in seeds]
        print(f"\n### Abstention — {dom} ({len(seeds)} seeds); fail without abstaining: {fmt(*ic_bootstrap(failure))}\n")
        print("| Signal | Failure AUROC | Seeds with certificate | Certified coverage | True risk |")
        print("| --- | --- | --- | --- | --- |")
        for m in per_seed[seeds[0]]["methods"]:
            g = lambda k: np.array([per_seed[s]["methods"][m][k] for s in seeds if m in per_seed[s]["methods"]], float)
            cert = g("certificate") > 0
            rr = g("true_risk")[cert]
            print(f"| {m} | {fmt(*ic_bootstrap(g('failure_auroc')), d=2)} | {int(cert.sum())}/{cert.size} | "
                  f"{g('certified_coverage').mean():.2f} | {(f'{rr.mean():.3f}' if rr.size else 'not applicable')} |")


def collective_prediction():
    data = load(DIR + "/collective_prediction_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        modes = per_seed[seeds[0]]["modes"]
        groups = list(next(iter(modes.values())))
        print(f"\n### Collective prediction — {dom} ({len(seeds)} seeds): scalar error\n")
        print("| Mode | " + " | ".join(groups) + " |\n| --- |" + " --- |" * len(groups))
        E = lambda m, g: {s: per_seed[s]["modes"][m][g]["MAE"] for s in seeds}
        for m in modes:
            print(f"| {m} | " + " | ".join(fmt(*ic_bootstrap(list(E(m, g).values()))) for g in groups) + " |")
        for m in modes:
            if m != "mean":
                print(f"\n{m} vs mean ({groups[-1]}): {phrase_ni(E(m, groups[-1]), E('mean', groups[-1]))}")


def efficiency():
    data = load(DIR + "/efficiency_*_s*.json")
    for dom, per_seed in sorted(data.items()):
        seeds = sorted(per_seed)
        curve = per_seed[seeds[0]]["curve"]
        ns = list(next(iter(curve.values())))
        print(f"\n### Data efficiency — {dom} ({len(seeds)} seeds): scalar error with k = 5 by "
              f"training patients per regime\n")
        print("| Memory | " + " | ".join(ns) + " |\n| --- |" + " --- |" * len(ns))
        for m in curve:
            print(f"| {m} | " + " | ".join(fmt(*ic_bootstrap([per_seed[s]["curve"][m][n]["k=5"]["scalars_MAE"]
                                                              for s in seeds if n in per_seed[s]["curve"][m]]))
                                           for n in ns) + " |")


def exhaustion():
    """Exhausting reserve: simulations spent and final error of the v0.8 colony vs greedy."""
    fs = sorted(glob.glob(DIR + "/budget_*_exhaust*.json"))
    if not fs:
        return
    print("\n### Stopping rule with an exhausting reserve\n")
    print("| Domain | Seed | Greedy: sim. / error | Colony v0.8: sim. / error | Savings | Loss |")
    print("| --- | --- | --- | --- | --- | --- |")
    for f in fs:
        r = json.load(open(f))
        if not {"greedy_value", "colony_v08"} <= set(r["strategies"]):
            continue                      # run with other strategies: this used to abort the summary
        g, c = r["strategies"]["greedy_value"][-1], r["strategies"]["colony_v08"][-1]
        print(f"| {r['domain']} | {r['seed']} | {g['accumulated']} / {g['new_scalars']:.3f} | "
              f"{c['accumulated']} / {c['new_scalars']:.3f} | {1 - c['accumulated'] / g['accumulated']:.0%} | "
              f"{c['new_scalars'] - g['new_scalars']:+.3f} |")


def ecology():
    fs = sorted(glob.glob(DIR + "/ecology_s*.json"))
    if not fs:
        return
    rs = [json.load(open(f)) for f in fs]
    print(f"\n### Ecology in continual learning ({len(rs)} seeds)\n")
    print("| Variant | Mean final error | Forgetting on healthy | Species | Coexisting pairs (Chesson) |")
    print("| --- | --- | --- | --- | --- |")
    for v in rs[0]["variants"]:
        end = [r["variants"][v]["mean_final_error"] for r in rs]
        forget = [r["variants"][v]["healthy_forgetting"] for r in rs]
        exp = [r["variants"][v]["stages"][-1]["species"] for r in rs]
        ch = [r["variants"][v]["stages"][-1].get("chesson", {}).get("coexistence_fraction", float("nan")) for r in rs]
        print(f"| {v} | {fmt(*ic_bootstrap(end))} | {fmt(*ic_bootstrap(forget))} | {np.mean(exp):.1f} | {np.nanmean(ch):.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DIR, help="campaign folder (the one the grid used)")
    ap.add_argument("--h1-sensitivity", action="store_true", help="only the post hoc H1 sensitivity analysis")
    args = ap.parse_args()
    DIR = args.dir
    if args.h1_sensitivity:
        h1_sensitivity()
        raise SystemExit
    novelty()
    budget()
    few_shot()
    baselines()
    system()
    bayes_memory()
    abstention()
    collective_prediction()
    efficiency()
    exhaustion()
    ecology()
