"""What exactly is certified? Failure event and observation model (v0.12.2, EXPLORATORY, seeds 3001+).

Theory review (docs/THEORY.md §2.2, §3): the preregistered failure event averages the normalized errors of the
two glucose outputs, so a 2-h error of 1.8 tolerances and an iAUC error of 0 count as a success; and the
preregistered observation model counts the scalars of a context meal as information on top of the curve they are
computed from. Here, on the glucose simulator:

  memories     "independent" (preregistered) and "curve" (no double counting)
  certificates failure = "mean" (preregistered), "max" (both outputs within tolerance), 0 (2-h glucose only)

For each (memory, certificate) at k = 2: certified coverage on NEW test patients and the realized selective risk
under each of the three events (a 3 x 3 table), plus the calibration of the 95 % interval of each output.

    EHO_THREADS=8 python experiments/exp_failure_rule.py 3001     # -> results/failure_rule_s3001.json
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eho import Twin  # noqa: E402
from eho.bayes_system import _split  # noqa: E402
from eho.domains.base import subset  # noqa: E402
from eho.preregistration import for_domain  # noqa: E402
from eho.provenance import provenance, results_dir  # noqa: E402
from exp_novelty import SETUP  # noqa: E402

if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))
K = 2
RULES = ("mean", "max", 0)


def events(err):
    """err [n, D] errors / tolerance -> dict of failure indicators per event."""
    return {"mean": err.mean(-1) > 1, "max": err.max(-1).values > 1, "2h": err[:, 0] > 1}


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3001
    n_test = int(os.environ.get("EHO_TEST_PATIENTS", "600"))
    t0 = time.time()
    pre = for_domain("glucose")
    tol = torch.tensor(pre["absolute_tolerance"], dtype=torch.float32)
    cfg = {"name": "failure_rule_glucose", "domain": {**SETUP["glucose"]["domain"], "calibration_episodes": 400},
           "colony": {"n_agents": 10, "protocols": [K], "calibration": "ltt", "risk": pre["risk"],
                      "delta": pre["delta"], "absolute_tolerance": pre["absolute_tolerance"]},
           "training": {"epochs": int(os.environ.get("EHO_EPOCHS", "20")), "seed": seed, "rate": "constant"}}
    g = Twin.from_config(cfg).train(verbose=False)
    test = g.calibration_data(round_no=2000)                     # NEW patients (another seed than calib/reference)
    if test["episode"].unique().numel() > n_test:
        keep = test["episode"].unique()[:n_test]
        test = subset(test, torch.nonzero(torch.isin(test["episode"], keep)).flatten())
    pairs = _split(test, K, seed=999_000 + seed)
    out = {"seed": seed, "k": K, "tolerance": pre["absolute_tolerance"], "risk": pre["risk"],
           "delta": pre["delta"], "n_test_patients": len(pairs), "memories": {}}
    for obs in ("independent", "curve"):
        g.fit_bayesian_memory(r=4, observation=obs)
        certs = {}
        for rule in RULES:
            g.calibrate_bayes(signal="bayes", protocols=[K], failure=rule)
            certs[str(rule)] = g.cert_bayes[K]
        preds = []
        for ctx, q in pairs:
            g.cert_bayes = {K: certs["mean"]}
            r = g.predict_bayes(subset(test, q), subset(test, ctx))
            acc = {}
            for name, c in certs.items():
                g.cert_bayes = {K: c}
                acc[name] = bool(g.predict_bayes(subset(test, q), subset(test, ctx))["accepted"][0])
            preds.append((r["scalars"][0], r["std"][0], test["scalars"][q][0], acc))
        P = torch.stack([p[0] for p in preds]); SD = torch.stack([p[1] for p in preds])
        Y = torch.stack([p[2] for p in preds]).float()
        err = (P - Y).abs() / tol
        ev = events(err)
        row = {"unconditional_failure": {e: float(v.float().mean()) for e, v in ev.items()},
               "coverage_95": {"2h": float(((P - Y).abs()[:, 0] <= 1.96 * SD[:, 0]).float().mean()),
                               "iAUC": float(((P - Y).abs()[:, 1] <= 1.96 * SD[:, 1]).float().mean())},
               "mean_sd": {"2h": float(SD[:, 0].mean()), "iAUC": float(SD[:, 1].mean())},
               "certificates": {}}
        for name, c in certs.items():
            a = torch.tensor([p[3][name] for p in preds])
            row["certificates"][name] = {
                "certified": bool(c.info.get("certificate", False)), "threshold": float(c.threshold),
                "coverage": float(a.float().mean()),
                "selective_risk": {e: (float(v[a].float().mean()) if a.any() else None) for e, v in ev.items()}}
        out["memories"][obs] = row
        print(obs, json.dumps(row), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    out["provenance"] = provenance()
    path = os.path.join(results_dir(), f"failure_rule_s{seed}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(path)


if __name__ == "__main__":
    main()
