"""Composite rule sentinel + certificate (v0.10.4) with the preregistered tolerances.

Question: the memory certificate does not protect out of distribution (it accepts almost everything under hidden shift).
Is it fixed by accepting only if the context sentinel does not alarm, certifying the threshold with that same rule?

A trained colony (EHO_AGENTS, 10 by default) and its Bayesian field memory. Absolute
tolerances, risk and δ from configs/preregistration.yaml. Test population declared in the preregistration:
60 % known, 20 % visible shift, 20 % hidden shift (48 + 16 + 16 patients, from exp_novelty.py).
One query per patient, k = 2 random context measurements.

Decisions compared (all with an LTT certificate):
    colony                  the v0.9 one (preregistered risk and tolerance)
    memory                  posterior uncertainty
    memory+ensemble         plus the disagreement between agents
    composite               context sentinel (α = 0.1) and memory
    composite+ensemble      context sentinel and memory+ensemble
    memory+context          uncertainty inflated by max(1, context surprise) (Birge ratio)
    composite+context       context sentinel and memory+context
Per population: coverage, selective risk and failure without abstention. The guarantee only holds on "known".
Also the failure rate of the memory without abstention with other tolerances (0.125, 0.25 and 0.5 SD), to
see whether the chosen one leaves anything to abstain from.

    PYTHONPATH=. python3 experiments/exp_composite_rule.py blood 100 [epochs]
    EHO_PREDICTOR=fno PYTHONPATH=. python3 experiments/exp_composite_rule.py burgers1d 100   # another base predictor
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "experiments")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho import Twin
from eho.domains import concat
from eho.domains.base import subset
from eho.preregistration import for_domain
from exp_novelty import SETUP, build_sets

RATE = os.environ.get("EHO_RATE", "constant")
ETQ = "cos" if RATE == "cosine" else ""
N_AGENTS = int(os.environ.get("EHO_AGENTS", "10"))
PREDICTOR = os.environ.get("EHO_PREDICTOR", "eho")      # v0.10.4: base predictor (eho | fno | transolver | ...)
EPOCH_SELECTION = os.environ.get("EHO_EPOCH_SELECTION", "last")   # v0.11.1: last | oob (operator agents only)
N_CAL, N_CAL_CEN, K = 400, 300, 2
# population SD of each output (the one that sets the tolerance; see configs/preregistration.yaml)
DE = {"blood": [0.197, 0.062], "burgers1d": [0.693, 1.207], "advdiff1d": [0.177, 0.703], "glucose": [4.934, 4.017]}
if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))


def one_per_patient(ds, k, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        ids = ids[torch.randperm(ids.numel(), generator=g)]
        out.append((subset(ds, ids[:k]), subset(ds, ids[k:k + 1])))
    return out


def auroc(score, positive):
    """P(score of a failure > that of a success), with ties counted as half. NaN if a class is missing."""
    pos, neg = score[positive], score[~positive]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    d = pos.unsqueeze(1) - neg.unsqueeze(0)
    return float((d > 0).float().mean() + 0.5 * (d == 0).float().mean())


def first(ds, n):
    eps = ds["episode"].unique()[:n]
    return subset(ds, torch.nonzero(torch.isin(ds["episode"], eps)).flatten())


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    t0 = time.time()
    pre = for_domain(name)
    cfg = {"name": f"compuesta_{name}", "domain": {**SETUP[name]["domain"], "calibration_episodes": N_CAL},
           "colony": {"n_agents": N_AGENTS, "protocols": [K], "calibration": "ltt", "risk": pre["risk"],
                       "delta": pre["delta"], "absolute_tolerance": pre["absolute_tolerance"]},
           "model": {"predictor": PREDICTOR},
           "training": {"epochs": epochs, "seed": seed, "rate": RATE, "epoch_selection": EPOCH_SELECTION}}
    g = Twin.from_config(cfg).train(verbose=False)
    g.fit_bayesian_memory(r=4)
    known, visible, hidden = build_sets(g, name, seed, n_ep=48)
    pops = {"known": known, "visible": first(visible, 16), "hidden": first(hidden, 16)}
    regs, d0 = g.cfg.domain.regimes, g.domain_variant(0)
    cal_cen = concat(*[d0.generate(1, 8, regs[i % len(regs)], 44_000_000 + 1000 * seed + i) for i in range(N_CAL_CEN)])
    tol = torch.tensor(pre["absolute_tolerance"])
    sd_pop = torch.tensor(DE[name])
    res = {"domain": name, "seed": seed, "epochs": epochs, "agents": N_AGENTS, "k": K, "predictor": PREDICTOR,
           "epoch_selection": EPOCH_SELECTION,
           "best_epochs": [getattr(a, "hive_info", {}).get("best_epoch") for a in g.agents],
           "absolute_tolerance": pre["absolute_tolerance"], "risk": pre["risk"], "delta": pre["delta"],
           "preregistration_confirmed": pre["confirmed"], "preregistration_fingerprint": pre["fingerprint"],
           "population": {p: int(ds["episode"].unique().numel()) for p, ds in pops.items()}}

    decisions = {}
    for label, signal, comp in (("memory", "bayes", False), ("memory+ensemble", "bayes+ensemble", False),
                                ("composite", "bayes", True), ("composite+ensemble", "bayes+ensemble", True),
                                # v0.10.4: uncertainty inflated by the context surprise (Birge ratio)
                                ("memory+context", "bayes+context", False),
                                ("composite+context", "bayes+context", True)):
        info = g.calibrate_bayes(protocols=[K], signal=signal, composite=comp, alpha_sentinel=0.1,
                                calib_sentinel=cal_cen if comp else None)[K]
        ok, fails, errs, alarms, supports = {}, {}, {}, {}, {}
        cert = g.cert_bayes[K]
        for p, ds in pops.items():
            o, f, e, a, ap = [], [], [], [], []
            for ctx, q in one_per_patient(ds, K, 7 + seed):
                r = g.predict_bayes(q, ctx)
                err = ((r["scalars"] - q["scalars"].float()).abs())[0]
                o.append(bool(r["accepted"][0])); f.append(not bool((err / tol).mean() <= 1)); e.append(err)   # NaN = failure
                pc = r.get("p_context_sentinel")
                a.append(pc is not None and pc <= 0.1)
                ap.append(float(cert.support(r["std"], pc)[0]))
            ok[p], fails[p], errs[p], alarms[p] = torch.tensor(o), torch.tensor(f), torch.stack(e), torch.tensor(a)
            supports[p] = torch.tensor(ap)
        decisions[label] = {"certificate": info, "per_population": {}}
        for p in pops:
            decisions[label]["per_population"][p] = {
                "coverage": float(ok[p].float().mean()),
                "selective_risk": float(fails[p][ok[p]].float().mean()) if ok[p].any() else float("nan"),
                "failure_without_abstention": float(fails[p].float().mean()),
                "sentinel_alarm": float(alarms[p].float().mean()) if comp else None}
        # signal quality, apart from LTT: AUROC of the support (low = will fail) to separate failures from successes
        for p in list(pops) + ["mixture"]:
            A_ = torch.cat(list(supports.values())) if p == "mixture" else supports[p]
            F_ = torch.cat(list(fails.values())) if p == "mixture" else fails[p]
            dest = decisions[label].setdefault("failure_auroc", {})
            dest[p] = auroc(-A_, F_)
        all_ok, all_f = torch.cat(list(ok.values())), torch.cat(list(fails.values()))
        decisions[label]["mixture"] = {"coverage": float(all_ok.float().mean()),
                                        "selective_risk": float(all_f[all_ok].float().mean()) if all_ok.any() else float("nan"),
                                        "failure_without_abstention": float(all_f.float().mean())}
        if label == "memory":           # does the tolerance leave anything to abstain from? (other multiples of the SD)
            res["memory_failure_by_tolerance"] = {
                p: {str(c): float(((errs[p] / (c * sd_pop)).mean(-1) > 1).float().mean()) for c in (0.125, 0.25, 0.5)}
                for p in pops}
            # v0.11.1: which output breaks the tolerance? (per output j: P(err_j > tol_j) and median err_j / tol_j)
            res["memory_failure_by_output"] = {
                p: {"p_exceeds": [float(x) for x in (errs[p] / tol > 1).float().mean(0)],
                    "median_ratio": [float(x) for x in (errs[p] / tol).median(0).values]}
                for p in pops}
    # colony (v0.9), same protocol: one query per patient with K context
    col = {}
    for p, ds in pops.items():
        o, f = [], []
        for ctx, q in one_per_patient(ds, K, 7 + seed):
            r = g.predict(q, ctx)
            o.append(bool(r["accepted"][0]))
            f.append(not bool(((r["scalars"] - q["scalars"].float()).abs()[0] / tol).mean() <= 1))   # NaN = failure
        o, f = torch.tensor(o), torch.tensor(f)
        col[p] = {"coverage": float(o.float().mean()),
                  "selective_risk": float(f[o].float().mean()) if o.any() else float("nan"),
                  "failure_without_abstention": float(f.float().mean())}
    decisions["colony"] = {"certificate": getattr(g.predictors[K], "ltt_info", None), "per_population": col}
    res["decisions"] = decisions
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    suffix = ("" if PREDICTOR == "eho" else f"_{PREDICTOR}") + ("_oob" if EPOCH_SELECTION == "oob" else "")
    out = f"{RES}/composite_{name}{ETQ}{suffix}_s{seed}.json"
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{name} s{seed} ({res['seconds']} s) -> {out}")
    print("memory failure by tolerance (multiple of the SD):", res["memory_failure_by_tolerance"])
    print("memory failure by output:", res["memory_failure_by_output"])
    for n, d in decisions.items():
        print(n, {p: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for p, x in d["per_population"].items()},
              "certificate:", (d["certificate"] or {}).get("certificate"))


if __name__ == "__main__":
    main()
