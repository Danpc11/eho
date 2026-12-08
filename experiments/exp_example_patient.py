"""Worked example for Figure 1 of the paper: one simulated patient of the glucose domain (exploratory, seed 3000+).

A twin is trained on healthy and T2D patients (as in exp_twin_bayes), the Bayesian memory is fitted, and for new
patients of each regime two meals are given as context. For one further meal we save the observed 0-4 h glucose
curve, the population (base) prediction and the memory's prediction with its 95 % band, plus the two outputs and
their tolerances; v0.12.2 also saves the prior (population) band, the posterior (m, Σ) of the latent state
and the Learn-then-Test scan behind the k = 2 certificate. Only simulated data: nothing from real participants is stored.

    python experiments/exp_example_patient.py 3000      # -> results/example_patient_s3000.json
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eho import Twin  # noqa: E402
from eho.domains.base import subset  # noqa: E402
from eho.preregistration import for_domain  # noqa: E402
from eho.provenance import provenance, results_dir  # noqa: E402
from exp_novelty import SETUP  # noqa: E402

if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    n_pat = int(os.environ.get("EHO_EXAMPLE_PATIENTS", "6"))
    pre = for_domain("glucose")
    cfg = {"name": "example_glucose", "domain": {**SETUP["glucose"]["domain"], "calibration_episodes": 400},
           "colony": {"n_agents": 10, "protocols": [0, 2, 5], "calibration": "ltt", "risk": pre["risk"],
                      "delta": pre["delta"], "absolute_tolerance": pre["absolute_tolerance"]},
           "training": {"epochs": 20, "seed": seed, "rate": "constant"}}
    g = Twin.from_config(cfg).train(verbose=False)
    g.fit_bayesian_memory(r=4)
    # record the Learn-then-Test scan behind the k = 2 certificate (Figure 1c): wrap the threshold search
    import eho.bayes_system as bs
    from eho.colony import binom_pvalue
    calls, ltt = [], bs.ltt_threshold

    def traced(support, fail, risk=0.1, delta=0.1, grid=None):
        calls.append((support.double().clone(), fail.bool().clone(), risk, delta, list(grid)))
        return ltt(support, fail, risk, delta, grid=grid)
    bs.ltt_threshold = traced
    g.calibrate_bayes(signal="bayes", protocols=[0, 2, 5])
    bs.ltt_threshold = ltt
    assert len(calls) == 3, len(calls)
    sup, fail, risk, delta, grid = calls[[0, 2, 5].index(2)]
    scan = []
    for lam in grid:
        acc = sup >= lam
        m, kf = int(acc.sum()), int((fail & acc).sum())
        scan.append({"threshold": float(lam), "accepted": m, "failures": kf, "p_value": float(binom_pvalue(kf, m, risk))})
    d0 = g.domain_variant(0)
    out = {"seed": seed, "tolerance": pre["absolute_tolerance"], "risk": pre["risk"], "patients": [],
           "ltt_scan_k2": {"delta": delta, "risk": risk, "n_calibration": int(sup.numel()),
                           "certified_threshold": float(g.cert_bayes[2].threshold), "scan": scan}}
    for i, regime in enumerate(["t2d", "healthy"] * (n_pat // 2)):
        ds = d0.generate(1, 3, regime, 77_000_000 + 1000 * seed + i)
        ctx, q = subset(ds, torch.arange(2)), subset(ds, torch.tensor([2]))
        r0 = g.predict_bayes(q, None)
        r2 = g.predict_bayes(q, ctx)
        rec = {"regime": regime,
               "context_fields": ctx["fields"].float().squeeze(-1).tolist(),
               "observed_field": q["fields"].float().flatten().tolist(),
               "observed_scalars": q["scalars"].float().flatten().tolist(),
               "base_field": r2["base_fields"].float().flatten().tolist(),
               "base_scalars": r0["scalars"].float().flatten().tolist(),
               "memory_field": r2["fields"].float().flatten().tolist(),
               "memory_scalars": r2["scalars"].float().flatten().tolist(),
               "memory_scalars_std": r2["std"].float().flatten().tolist(),
               "accepted": bool(r2["accepted"][0]),
               "prior_scalars_std": r0["std"].float().flatten().tolist(),
               "prior_field_std": r0["fields_std"].float().flatten().tolist() if "fields_std" in r0 else None,
               "posterior_mean": r2["m"].float().flatten().tolist(),
               "posterior_cov": r2["Sigma"].float().tolist(),
               "context_conditions": ctx["cond"].float().tolist() if "cond" in ctx else None,
               "query_condition": q["cond"].float().tolist() if "cond" in q else None}
        for key in ("fields_std", "std_fields"):
            if key in r2:
                rec["memory_field_std"] = r2[key].float().flatten().tolist()
        out["patients"].append(rec)
    out["provenance"] = provenance()
    path = os.path.join(results_dir(), f"example_patient_s{seed}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(path, list(r2.keys()))


if __name__ == "__main__":
    main()
