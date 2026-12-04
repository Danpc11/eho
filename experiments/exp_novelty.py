"""Claim 2 (v0.7): what detects the new, and why?

A trained colony; three test sets per domain:
    known      same regimes as training, new episodes
    visible    the shift shows in the inputs (high frequency; polycythemia in blood)
    hidden     the shift is only in the hidden parameters or in the physics (extreme regime;
               in blood, the Pries law as truth: same inputs, different physics)

Detectors: all those in eho/baselines.py (inputs, features, key, plasmodial cosine and
resistance, ensemble) plus site inspection, which does use context labels.
AUROC per sample and per episode, with a 95 % bootstrap interval.

    PYTHONPATH=. python3 experiments/exp_novelty.py advdiff1d 0 [epochs]
    PYTHONPATH=. python3 experiments/exp_novelty.py burgers1d 0
    PYTHONPATH=. python3 experiments/exp_novelty.py blood 0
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
from eho.baselines import novelty_detectors, auroc_ic, episode_mean
from eho.active import inspection_errors
from eho.sentinel import Sentinel, choose_probe

SETUP = {
    "advdiff1d": dict(domain={"name": "advdiff1d", "regimes": ["diffusive", "advective"]},
                  visible=dict(changes={"k_min": 4}), hidden=dict(regime="extreme")),
    "burgers1d": dict(domain={"name": "burgers1d", "regimes": ["viscous", "low_viscosity"]},
                      visible=dict(changes={"k_min": 4}), hidden=dict(regime="extreme")),
    "blood": dict(domain={"name": "blood", "simulators": [{"simulator": "quemada"}, {"simulator": "carreau"}],
                            "regimes": ["healthy", "t2d"]},
                   visible=dict(changes={"H_range": (0.55, 0.70)}), hidden=dict(changes={"simulator": "pries"})),
    # v0.12: meal response (Dalla Man 2007); visible: very large meals; hidden: failing beta cells
    "glucose": dict(domain={"name": "glucose", "regimes": ["healthy", "t2d"]},
                    visible=dict(changes={"carb_range": (150.0, 250.0)}), hidden=dict(regime="insulin_deficient")),
}


def build_sets(g, name, seed, n_ep=16, per=8):
    s = SETUP[name]
    regs = g.cfg.domain.regimes
    known_d = g.domain_variant(0)
    vis_d = g.domain_variant(0, **s["visible"].get("changes", {}))
    hid_d = g.domain_variant(0, **s["hidden"].get("changes", {}))
    mk = lambda d, reg_fn, base: concat(*[d.generate(1, per, reg_fn(i), base + i) for i in range(n_ep)])
    known = mk(known_d, lambda i: regs[i % len(regs)], 40_000_000 + 1000 * seed)
    visible = mk(vis_d, lambda i: regs[i % len(regs)], 40_300_000 + 1000 * seed)
    hreg = s["hidden"].get("regime")
    hidden = mk(hid_d, (lambda i: hreg) if hreg else (lambda i: regs[i % len(regs)]), 40_600_000 + 1000 * seed)
    return known, visible, hidden


RATE = os.environ.get("EHO_RATE", "constant")       # cosine: learning-rate decay (v0.9)
ETQ = "cos" if RATE == "cosine" else ""


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    t0 = time.time()
    cfg = {"name": f"novelty_{name}", "domain": SETUP[name]["domain"], "colony": {"n_agents": 4},
           "training": {"epochs": epochs, "seed": seed, "rate": RATE}}
    g = Twin.from_config(cfg).train(verbose=False)
    known, visible, hidden = build_sets(g, name, seed)
    ref = g.validation
    res = {"domain": name, "seed": seed, "epochs": epochs, "detectors": {}}
    S = {k: novelty_detectors(g.agents, ref, ds) for k, ds in
         [("known", known), ("visible", visible), ("hidden", hidden)]}
    # site inspection (uses labels): mean agent error with k = 2 context
    insp = {k: torch.stack([inspection_errors(a, ds, k=2)[:, 0] for a in g.agents]).mean(0)
            for k, ds in [("known", known), ("visible", visible), ("hidden", hidden)]}
    for k in S:
        S[k]["labeled_inspection"] = insp[k]
    # v0.8: sentinel (normalized ACh/NE surprise + conformal martingale) and active probing
    calib = concat(*[g.domain_variant(0).generate(1, 8, regs_[i % len(regs_)], 41_000_000 + 1000 * seed + i)
                     for i, regs_ in [(i, g.cfg.domain.regimes) for i in range(60)]])
    cen = Sentinel(g.agents, g.scale, k=None).fit(calib, seed=seed)
    sets = {"known": known, "visible": visible, "hidden": hidden}
    alarms = {}
    for k, ds in sets.items():
        ne, lm, eps_ = cen.episode_scores(ds, seed=seed)
        bcast = lambda v: torch.stack([v[eps_ == e][0] for e in ds["episode"]])
        S[k]["surprise_sentinel"] = bcast(ne)
        zs = cen.scores(ds, seed=seed)                                   # classical baseline (v0.9.6)
        S[k]["cusum_per_patient"] = bcast(torch.tensor([cen.cusum(zs[ds["episode"] == e]) for e in eps_]))
        S[k]["martingale_sentinel"] = bcast(lm)
        alarms[k] = float((lm >= torch.log(torch.tensor(1 / cen.alpha))).float().mean())
        for label, rand in (("random_probe_3", True), ("active_probe_3", False)):
            idx = choose_probe(g.agents, ds, 3, g.scale, seed=seed, random=rand)
            ne3, _, _ = cen.episode_scores(ds, idx=idx, seed=seed)
            S[k][f"sentinel_{label}"] = bcast(ne3)
    res["martingale_alarm_rate"] = alarms
    # v0.9.2: per-patient alarm with a conformal p-value across patients; 64 extra known ones to measure
    # the false alarm rate well
    extra = concat(*[g.domain_variant(0).generate(1, 8, g.cfg.domain.regimes[i % len(g.cfg.domain.regimes)],
                                                     42_000_000 + 1000 * seed + i) for i in range(64)])
    res["alarm_per_patient"] = {k: float(cen.patient_alarms(ds, seed=seed)[0].float().mean())
                                  for k, ds in {**sets, "known_64": extra}.items()}
    res["n_calibration_patients"] = int(cen.cal_ep.numel())
    eps = {"known": known["episode"], "visible": visible["episode"], "hidden": hidden["episode"]}
    for det in S["known"]:
        row = {}
        for shift in ("visible", "hidden"):
            a, lo, hi = auroc_ic(S["known"][det], S[shift][det], n_boot=500, seed=seed)
            ek, _ = episode_mean(S["known"][det], eps["known"])
            es, _ = episode_mean(S[shift][det], eps[shift])
            ae, loe, hie = auroc_ic(ek, es, n_boot=500, seed=seed)
            row[shift] = {"auroc": a, "ic95": [lo, hi], "episode_auroc": ae, "ic95_episode": [loe, hie]}
        res["detectors"][det] = row
    res["seconds"] = round(time.time() - t0, 1)
    out = f"{RES}/novelty_{name}{ETQ}_s{seed}.json"
    res["provenance"] = provenance()
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{name} s{seed} ({res['seconds']} s)")
    print(f"{'detector':28s} {'visible':>16s} {'hidden':>16s}")
    for det, r in res["detectors"].items():
        f = lambda x: f"{x['auroc']:.2f} [{x['ic95'][0]:.2f},{x['ic95'][1]:.2f}]"
        print(f"{det:28s} {f(r['visible']):>16s} {f(r['hidden']):>16s}")


if __name__ == "__main__":
    main()
