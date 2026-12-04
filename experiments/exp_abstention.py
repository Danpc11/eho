"""Are the bee dynamics needed to abstain? (v0.9.5)

Same frozen agents, same prediction (the mean) and same Learn-then-Test certification for all
confidence scores:
    std            -standard deviation across agents
    mad            -median absolute deviation across agents
    distance       -mean distance between pairs of agents
    inspection     -context inspection error (mean over agents)
    confidence     mean confidence exp(-error / 2τ)
    classifier     logistic regression of failure on the first three (trained on validation)
    colony         final support of the bee dynamics
Test metrics: AUROC for detecting failures (scaled error > tolerance), area under the
risk-coverage curve (lower is better), coverage certified by LTT at the requested risk, true risk on the
accepted and milliseconds per prediction.

    PYTHONPATH=. python3 experiments/exp_abstention.py burgers1d 0 [epochs]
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
from eho.colony import ColonyPredictor, ltt_grid, ltt_threshold
from eho.hive import predict_with_inspection
from eho.baselines import auroc

SETUP = {"blood": (["healthy", "t2d"], "prediabetes", [{"simulator": "quemada"}, {"simulator": "carreau"}]),
         "advdiff1d": (["diffusive", "advective"], "mixed", None), "burgers1d": (["viscous", "low_viscosity"], "intermediate", None)}
BASE, RISK, DELTA, TOL = 60_000_000, 0.1, 0.1, 1.0
RISKS = (0.1, 0.2, 0.3, 0.4)


def scores(P, CE, scale, pr, clf=None):
    Ps = P / scale
    sd = Ps.std(0).mean(-1)
    med = Ps.median(0).values
    mad = (Ps - med).abs().median(0).values.mean(-1)
    A = P.shape[0]
    dist = torch.stack([(Ps[i] - Ps[j]).abs().mean(-1) for i in range(A) for j in range(i + 1, A)]).mean(0)
    insp = CE.mean(0)
    conf = pr.confidence(CE).mean(0)
    t0 = time.perf_counter()
    _, _, sup = pr.predict(P, CE)
    ms_col = (time.perf_counter() - t0) / P.shape[1] * 1000
    out = {"std": -sd, "mad": -mad, "distance": -dist, "inspection": -insp, "confidence": conf, "colony": sup}
    X = torch.stack([sd, mad, insp], -1).log1p()
    if clf is not None:
        out["classifier"] = -torch.sigmoid(((X - clf["mu"]) / clf["sd"]) @ clf["w"] + clf["b"])
    return out, X, ms_col


def fit_clf(X, fail):
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    w, b = torch.zeros(X.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(300):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(((X - mu) / sd) @ w + b, fail.float()) + 1e-2 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return {"mu": mu, "sd": sd, "w": w.detach(), "b": b.detach()}


def aurc(score, err):
    e = err[score.argsort(descending=True)]
    return float((e.cumsum(0) / torch.arange(1, e.numel() + 1)).mean())


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    regs, inter, sims = SETUP[name]
    dom = {"name": name, "regimes": regs}
    if sims:
        dom["simulators"] = sims
    g = Twin.from_config({"name": f"abs_{name}", "domain": dom, "colony": {"n_agents": 4},
                             "training": {"epochs": epochs, "seed": seed,
                                               "rate": os.environ.get("EHO_RATE", "constant")}}).train(verbose=False)
    from eho.preregistration import for_domain
    pre = for_domain(name)
    TOL_ABS = torch.tensor(pre["absolute_tolerance"])
    d0 = g.domain_variant(0)
    mix = lambda base, n: concat(*[d0.generate(1, 8, (regs + [inter])[i % 3], base + i) for i in range(n)])
    calib, test = mix(BASE + 100_000 * seed, 90), mix(BASE + 100_000 * seed + 50_000, 60)
    pr = g.predictor
    data = {}
    for k, ds in (("val", g.validation), ("calib", calib), ("test", test)):
        P, Y, CE, ep = predict_with_inspection(g.agents, ds, k=2, return_episodes=True)
        err = ((P.mean(0) - Y).abs() / TOL_ABS).mean(-1)              # v0.10: preregistered absolute tolerance
        data[k] = dict(P=P, CE=CE, err=err, fail=err > 1.0, ep=ep)
    _, Xv, _ = scores(data["val"]["P"], data["val"]["CE"], g.scale, pr)
    clf = fit_clf(Xv, data["val"]["fail"])
    S = {k: scores(d["P"], d["CE"], g.scale, pr, clf) for k, d in data.items()}
    one = torch.tensor([int(torch.nonzero(data["calib"]["ep"] == e)[0]) for e in data["calib"]["ep"].unique()])
    res = {"domain": name, "seed": seed, "risk": RISK, "delta": DELTA,
           "preregistration": {"fingerprint": pre["fingerprint"], "confirmed": pre["confirmed"],
                           "absolute_tolerance": pre["absolute_tolerance"]},
           "test_failure_rate": float(data["test"]["fail"].float().mean()),
           "ms_per_colony_prediction": S["test"][2], "methods": {}}
    for m in S["test"][0]:
        sv, sc, st = S["val"][0][m], S["calib"][0][m], S["test"][0][m]
        row = {"failure_auroc": auroc(-st[~data["test"]["fail"]], -st[data["test"]["fail"]]),
                "aurc": aurc(st, data["test"]["err"]), "by_risk": {}}
        # v0.9.6: certifiable risk-coverage frontier. With risk 0.1 nothing was certified (20-34 % of
        # failures in test); a grid of risks is swept to see which one is attainable.
        for risk in RISKS:
            thr, info = ltt_threshold(sc[one], data["calib"]["fail"][one], risk, DELTA,
                                      grid=ltt_grid(sv, one.numel(), risk, DELTA, reference_fail=data["val"]["fail"]))
            acc = st >= thr
            # v0.9.7: the certificate is per OBSERVATION (one random query per patient). The other two
            # clinical readings are also reported; they are NOT certified.
            ft, ept = data["test"]["fail"], data["test"]["ep"]
            per_pat = [(ft[(ept == e) & acc].float().mean(), ft[(ept == e) & acc].any())
                       for e in ept.unique() if bool(((ept == e) & acc).any())]
            row["by_risk"][str(risk)] = {
                "certificate": info["certificate"], "coverage": float(acc.float().mean()),
                "true_risk": float(ft[acc].float().mean()) if acc.any() else float("nan"),
                "mean_risk_per_patient": float(torch.stack([a for a, _ in per_pat]).mean()) if per_pat else float("nan"),
                "patients_with_any_failure": float(torch.stack([b for _, b in per_pat]).float().mean()) if per_pat else float("nan")}
        r0 = row["by_risk"][str(RISK)]
        row.update(certificate=r0["certificate"], certified_coverage=r0["coverage"], true_risk=r0["true_risk"])
        res["methods"][m] = row
        print(m, round(row["failure_auroc"], 3), round(row["aurc"], 3),
              {k: (round(v["coverage"], 2), round(v["true_risk"], 2)) for k, v in row["by_risk"].items()}, flush=True)
    # v0.9.7: the signal that would be certified is chosen ONLY on the reference (validation) and frozen before
    # looking at calibration and test. The others remain as a methodological comparison: choosing a posteriori
    # the best of 7 signals x 4 risks would invalidate the reading of the certificate.
    auroc_ref = {m: auroc(-S["val"][0][m][~data["val"]["fail"]], -S["val"][0][m][data["val"]["fail"]]) for m in S["val"][0]}
    chosen = max(auroc_ref, key=lambda m: -1.0 if auroc_ref[m] != auroc_ref[m] else auroc_ref[m])
    res["signal_chosen_on_reference"] = {"signal": chosen, "reference_auroc": auroc_ref[chosen],
                                          "result": res["methods"][chosen]}
    print("signal chosen on the reference:", chosen, flush=True)
    res["provenance"] = provenance()
    json.dump(res, open(f"{RES}/abstention_{name}_s{seed}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
