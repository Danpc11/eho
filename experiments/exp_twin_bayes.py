"""The Bayesian memory as a system inside Twin (v0.10.4): prediction, abstention and sentinel.

A trained colony (EHO_AGENTS agents, 10 by default) and its Bayesian field memory. Test populations from
exp_novelty.py: known, visible shift in the inputs and hidden shift (same inputs, different physics).

A. Prediction with k = 0, 2, 5 patient measurements (scalars: MAE on the colony scale; fields:
   RMSE over the RMS of the population fields): base (ensemble mean),
   colony with context (Twin.predict), Bayesian memory with only scalars observed and with
   scalars and fields observed.
B. Abstention with k = k_context: the LTT certificate of the colony (v0.9) vs that of the memory with two
   signals (posterior uncertainty; plus the disagreement between agents). Per population: coverage,
   selective risk (fraction of accepted that fail the tolerance) and failure rate without abstention.
   The guarantee only holds on the calibration population (known); the others measure what happens outside.
C. Sentinel, α = 0.1: Bayesian sentinel vs the v0.8 one (ACh/NE surprise), both with a per-patient
   conformal p-value. False alarms on the known; power on the shifts.

    PYTHONPATH=. python3 experiments/exp_twin_bayes.py burgers1d 0 [epochs]
"""
import copy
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
from eho.sentinel import Sentinel
from exp_novelty import SETUP, build_sets
from eho.preregistration import for_domain

RATE = os.environ.get("EHO_RATE", "constant")
ETQ = "cos" if RATE == "cosine" else ""
ALPHA, KS = 0.1, (0, 2, 5)
N_AGENTS = int(os.environ.get("EHO_AGENTS", "10"))
N_CAL = int(os.environ.get("EHO_N_CAL", "400"))   # calibration patients for the certificates (LTT)
N_CAL_SENTINEL = 300          # the conformal guarantee is marginal: with 120 patients a single calibration
                               # can give 0.05-0.16 false alarms with α = 0.1 (v0.10.4)
if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))


def per_patient(ds, k, seed):
    """List of (context, query): k random measurements and one query per patient."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        ids = ids[torch.randperm(ids.numel(), generator=g)]
        out.append((subset(ds, ids[:k]) if k else None, subset(ds, ids[k:k + 1])))
    return out


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    t0 = time.time()
    pre = for_domain(name)
    cfg = {"name": f"gemelo_bayes_{name}", "domain": {**SETUP[name]["domain"], "calibration_episodes": N_CAL},
           # v0.10.4: the colony also with an LTT certificate (by default it is calibrated by coverage, with no guarantee)
           # v0.12.1: the preregistered absolute tolerance, risk and δ (before: the default relative tolerance)
           "colony": {"n_agents": N_AGENTS, "protocols": [0, 2, 5], "calibration": "ltt", "risk": pre["risk"],
                      "delta": pre["delta"], "absolute_tolerance": pre["absolute_tolerance"]},
           "training": {"epochs": epochs, "seed": seed, "rate": RATE}}
    g = Twin.from_config(cfg).train(verbose=False)
    g.fit_bayesian_memory(r=4)
    known, visible, hidden = build_sets(g, name, seed, n_ep=40)
    pops = {"known": known, "visible": visible, "hidden": hidden}
    kc = g.cfg.colony.k_context
    res = {"domain": name, "seed": seed, "epochs": epochs, "k_context": kc, "agents": N_AGENTS,
           "sentinel_calibration_patients": N_CAL_SENTINEL,
           "certificate_calibration_patients": N_CAL, "absolute_tolerance": pre["absolute_tolerance"],
           "preregistration_fingerprint": pre["fingerprint"], "preregistration_confirmed": pre["confirmed"]}

    # ---------------------------------------------------------------- A. prediction
    A = {}
    for p, ds in pops.items():
        A[p] = {}
        scale_fields = ds["fields"].float().pow(2).mean().sqrt().clamp(min=1e-8)
        for k in KS:
            acc = {m: [] for m in ("base", "colony", "bayes_scalars", "bayes_fields")}
            accf = {m: [] for m in ("base", "colony", "bayes_scalars", "bayes_fields")}
            for ctx, q in per_patient(ds, k, 1000 * seed + k):
                y, f = q["scalars"].float(), q["fields"].float()
                rc = g.predict(q, ctx)
                rs = g.predict_bayes(q, ctx, use_fields=False)
                rf = g.predict_bayes(q, ctx, use_fields=True)
                for m, (ps, pf) in {"base": (rf["base"], rf["base_fields"]), "colony": (rc["scalars"], rc["fields"]),
                                    "bayes_scalars": (rs["scalars"], rs["fields"]),
                                    "bayes_fields": (rf["scalars"], rf["fields"])}.items():
                    acc[m].append(float(((ps - y).abs() / g.scale).mean()))
                    accf[m].append(float((pf - f).pow(2).mean().sqrt() / scale_fields))
            mean = lambda v: float(torch.tensor(v).mean())
            A[p][str(k)] = {"scalars_scaled_mae": {m: mean(v) for m, v in acc.items()},
                            "fields_relative_rmse": {m: mean(v) for m, v in accf.items()}}
    res["A_prediction"] = A

    # ---------------------------------------------------------------- B. abstention
    B = {}
    certs = {}
    for signal in ("bayes", "bayes+ensemble"):
        certs[signal] = g.calibrate_bayes(signal=signal, protocols=[0, 2, 5])[kc]     # same δ split as the colony
        B_s = {}
        for p, ds in pops.items():
            ok, fails = [], []
            cert = g.cert_bayes[kc]
            for ctx, q in per_patient(ds, kc, 7 + seed):
                r = g.predict_bayes(q, ctx)
                ok.append(bool(r["accepted"][0])); fails.append(bool(cert.fails(r["scalars"], q["scalars"].float())[0]))
            ok, fails = torch.tensor(ok), torch.tensor(fails)
            B_s[p] = {"coverage": float(ok.float().mean()),
                      "selective_risk": float(fails[ok].float().mean()) if ok.any() else float("nan"),
                      "failure_without_abstention": float(fails.float().mean())}
        B[f"memory_{signal}"] = B_s
    B_c = {}
    for p, ds in pops.items():
        r = g.evaluate_collective(ds, k=kc)
        B_c[p] = {"coverage": r["coverage"], "selective_risk": r["selective_risk"]}
    B["colony"] = B_c
    res["B_abstention"] = B
    res["B_certificates"] = {**{f"memory_{s}": c for s, c in certs.items()},
                             "colony": getattr(g.predictors[kc], "ltt_info", None)}

    # ---------------------------------------------------------------- C. sentinel
    regs, d0 = g.cfg.domain.regimes, g.domain_variant(0)
    calib = concat(*[d0.generate(1, 8, regs[i % len(regs)], 43_000_000 + 1000 * seed + i) for i in range(N_CAL_SENTINEL)])
    g.calibrate_bayes_sentinel(calib=calib, alpha=ALPHA)
    cen = Sentinel(g.agents, g.scale, k=None, alpha=ALPHA).fit(calib, seed=seed)
    C = {"bayes_sentinel": {}, "sentinel_v08": {}}
    for p, ds in pops.items():
        est = g.monitor_bayes(ds, seed=seed)["states"]
        C["bayes_sentinel"][p] = sum(e == "out_of_distribution" for e in est) / len(est)
        C["sentinel_v08"][p] = float(cen.patient_alarms(ds, seed=seed)[0].float().mean())
    res["C_alarm_rate"] = C
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    out = f"{RES}/twin_bayes_{name}{ETQ}_s{seed}.json"
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{name} s{seed} ({res['seconds']} s) -> {out}")
    for p in pops:
        print(f"A {p:9s} k=2 scalars", {m: round(v, 3) for m, v in A[p]["2"]["scalars_scaled_mae"].items()})
        print(f"A {p:9s} k=2 fields ", {m: round(v, 3) for m, v in A[p]["2"]["fields_relative_rmse"].items()})
    for m, d in B.items():
        print("B", m, {p: {k: round(v, 3) for k, v in x.items()} for p, x in d.items()})
    print("C", C)


if __name__ == "__main__":
    main()
