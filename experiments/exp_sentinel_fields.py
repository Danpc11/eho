"""Does the Bayesian sentinel improve if it also scores the measured fields? (v0.12.1, EXPLORATORY, post hoc)

The confirmatory analysis (seeds 1000-1009, RESULTS.md) found that the Bayesian sentinel does not detect the
hidden shift of glucose (failing beta cells; alarm rate 0.32 vs 0.34 of the v0.8 sentinel). Up to v0.12.0 its
score uses only the scalar outputs of the measurements outside the context; that shift changes mainly the SHAPE
of the glucose curve. This experiment compares, on NEW seeds (2000+; the confirmatory ones are spent), the
sentinel with score = scalars (as before), fields, scalars+fields, latent (how atypical the inferred patient
state is) and all, and the v0.8 sentinel. It is exploratory
and does not replace the confirmatory H3 numbers.

Same protocol as part C of exp_twin_bayes.py: a trained colony (EHO_AGENTS agents), its Bayesian field memory,
k = k_context, 300 calibration patients from the known domain, α = 0.1, 40 patients per test population
(known, visible shift, hidden shift). Per population: alarm rate. Per detector: AUROC of the score for telling
each shifted population from the known one (independent of α).

    PYTHONPATH=. python3 experiments/exp_sentinel_fields.py glucose 2000 [epochs]
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, ".")
from eho.provenance import provenance, results_dir
RES = results_dir()
from eho import Twin
from eho.domains import concat
from eho.baselines import auroc
from eho.bayes_system import BayesSentinel, SENTINEL_SCORES
from eho.sentinel import Sentinel
from exp_novelty import SETUP, build_sets

RATE = os.environ.get("EHO_RATE", "constant")
ETQ = "cos" if RATE == "cosine" else ""
N_AGENTS = int(os.environ.get("EHO_AGENTS", "10"))
N_CAL_SENTINEL, ALPHA = 300, 0.1
if os.environ.get("EHO_THREADS"):
    torch.set_num_threads(int(os.environ["EHO_THREADS"]))


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    if 1000 <= seed <= 1009:
        raise SystemExit("seeds 1000-1009 are the confirmatory ones: use new seeds (2000+)")
    t0 = time.time()
    cfg = {"name": f"sentinel_fields_{name}", "domain": SETUP[name]["domain"],
           "colony": {"n_agents": N_AGENTS}, "training": {"epochs": epochs, "seed": seed, "rate": RATE}}
    g = Twin.from_config(cfg).train(verbose=False)
    g.fit_bayesian_memory(r=4)
    known, visible, hidden = build_sets(g, name, seed, n_ep=40)
    pops = {"known": known, "visible": visible, "hidden": hidden}
    regs, d0 = g.cfg.domain.regimes, g.domain_variant(0)
    calib = concat(*[d0.generate(1, 8, regs[i % len(regs)], 43_000_000 + 1000 * seed + i) for i in range(N_CAL_SENTINEL)])
    g.audit_splits(calib)
    mb, k = g._mb(), g.cfg.colony.k_context
    res = {"domain": name, "seed": seed, "epochs": epochs, "agents": N_AGENTS, "k": k, "alpha": ALPHA,
           "calibration_patients": N_CAL_SENTINEL, "exploratory": True, "alarm_rate": {}, "auroc_vs_known": {}}
    has_fields = calib.get("fields") is not None and calib["fields"].numel() > 0
    for score in SENTINEL_SCORES:
        if score in ("fields", "scalars+fields") and not has_fields:
            continue
        cen = BayesSentinel(k, ALPHA, use_fields=True, score=score).fit(mb, g.agents, calib, seed=seed)
        z = {p: cen.scores(mb, g.agents, ds, seed)[0] for p, ds in pops.items()}
        pv = {p: cen.pvalues(mb, g.agents, ds, seed)[0] for p, ds in pops.items()}
        res["alarm_rate"][f"bayes_{score}"] = {p: float((v[~torch.isnan(v)] <= ALPHA).float().mean()) for p, v in pv.items()}
        if score == "all":                    # two tests: rank by the combined p-value (smaller = more surprising)
            z = {p: -v for p, v in pv.items()}
        res["auroc_vs_known"][f"bayes_{score}"] = {p: auroc(z["known"][~torch.isnan(z["known"])], z[p][~torch.isnan(z[p])])
                                                   for p in ("visible", "hidden")}
    v08 = Sentinel(g.agents, g.scale, k=None, alpha=ALPHA).fit(calib, seed=seed)
    res["alarm_rate"]["sentinel_v08"] = {p: float(v08.patient_alarms(ds, seed=seed)[0].float().mean()) for p, ds in pops.items()}
    res["seconds"] = round(time.time() - t0, 1)
    res["provenance"] = provenance()
    out = f"{RES}/sentinel_fields_{name}{ETQ}_s{seed}.json"
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(name, seed, json.dumps(res["alarm_rate"]), json.dumps(res["auroc_vs_known"]), res["seconds"], "s")


if __name__ == "__main__":
    main()
