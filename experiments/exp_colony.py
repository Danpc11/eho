"""Experiment G (v0.3): calibrated, diverse colony with site inspection.

Blood domain: the agents are trained with TWO different simulators (Quemada and Carreau-Yasuda,
stand-ins for Mirheo and HemoCell) and "reality" differs from both (geometric mean).
advdiff1d domain: diversity only in data, architecture and memory.

Tests:
  in distribution          new prediabetes patients (blood) / mixed-regime fluids (advdiff1d)
  out of distribution      blood: new geometry (D = 3-5.5 μm); advdiff1d: extreme regime
Rules compared (all calibrated on validation to the same target coverage, 80 %):
  diverse colony with inspection    calibrated quorum + confidence from context error
  diverse weighted average          same signal, abstention by mean context error
  homogeneous colony with inspection  same 4 agents without diversity
Also, selection of the next experiment (blood only): candidates with 20 % new geometries.
Usage: python experiments/exp_colony.py <blood|advdiff1d> <seed> [epochs]
"""
import json, sys
import torch

sys.path.insert(0, ".")
from eho import default_device
from eho.domains import Blood, AdvectionDiffusion1D, concat
from eho.hive import build_hive, predict_with_inspection, candidate_scores
from eho.colony import ColonyPredictor, BeeColony, colony_select


def setup(name, seed):
    if name == "blood":
        doms = [Blood(simulator="quemada"), Blood(simulator="carreau")]
        regs = ["healthy", "t2d"]
        trains = [concat(*[d.generate(60, 8, r, 1000 * seed + 10 * j + i) for i, r in enumerate(regs)])
                  for j, d in enumerate(doms)]
        real = Blood(simulator="real")
        val = concat(*[real.generate(8, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(regs)])
        idd = real.generate(20, 10, "prediabetes", 555)
        odd = Blood(simulator="real", D_range=(3.0, 5.5)).generate(20, 10, "prediabetes", 556)
        return doms, trains, val, idd, odd, 2
    dom = AdvectionDiffusion1D()
    regs = ["diffusive", "advective"]
    tr = concat(*[dom.generate(60, 8, r, 1000 * seed + i) for i, r in enumerate(regs)])
    val = concat(*[dom.generate(10, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(regs)])
    return [dom], [tr], val, dom.generate(20, 10, "mixed", 555), dom.generate(20, 10, "extreme", 556), 5


def evaluate_rule(acc, pred, Y, scale, is_ood):
    err = ((pred - Y).abs() / scale).mean(-1)
    return {"coverage": float(acc.float().mean()),
            "accepted_error": float(err[acc].mean()) if acc.any() else None,
            "accepted_inside": float(acc[~is_ood].float().mean()),
            "accepted_outside": float(acc[is_ood].float().mean())}


def run_hive(agents, val, idd, odd, target=0.8):
    Pv, Yv, CEv = predict_with_inspection(agents, val)
    scale = (Pv.mean(0) - Yv).abs().median(0).values.clamp(min=1e-4) * 2.0
    Pi, Yi, CEi = predict_with_inspection(agents, idd)
    Po, Yo, CEo = predict_with_inspection(agents, odd)
    P, Y, CE = torch.cat([Pi, Po], 1), torch.cat([Yi, Yo]), torch.cat([CEi, CEo], 1)
    is_ood = torch.cat([torch.zeros(Yi.shape[0], dtype=torch.bool), torch.ones(Yo.shape[0], dtype=torch.bool)])
    out = {"mean_error_without_abstention": float(((P.mean(0) - Y).abs() / scale).mean())}
    # calibrated colony with inspection
    cp = ColonyPredictor(scale).fit(Pv, Yv, CEv, target_coverage=target)
    pred, acc, _ = cp.predict(P, CE)
    out["colony_inspection"] = evaluate_rule(acc, pred, Y, scale, is_ood)
    # weighted average with the same signal, calibrated the same way
    tau = CEv.median(1).values.clamp(min=1e-6).unsqueeze(-1)
    def wmean(P_, CE_):
        w = torch.exp(-CE_ / (2 * tau)); w = w / w.sum(0, keepdim=True)
        return (w.unsqueeze(-1) * P_).sum(0)
    thr = CEv.mean(0).quantile(target)
    out["weighted_average"] = evaluate_rule(CE.mean(0) <= thr, wmean(P, CE), Y, scale, is_ood)
    # colony without inspection (agreement only), calibrated
    cp0 = ColonyPredictor(scale).fit(Pv, Yv, None, target_coverage=target)
    pred0, acc0, _ = cp0.predict(P, None)
    out["colony_agreement_only"] = evaluate_rule(acc0, pred0, Y, scale, is_ood)
    return out


if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    dev = default_device()
    doms, trains, val, idd, odd, dv = setup(name, seed)
    res = {"domain": name, "seed": seed}
    for label, diverse in [("diverse", True), ("homogeneous", False)]:
        agents = build_hive(doms, trains, val, n_agents=4, diverse=diverse, epochs=epochs, d_val=dv,
                            seed=seed, device=dev)
        res[label] = run_hive(agents, val, idd, odd)
        res[label]["agents"] = [m.hive_info for m in agents]
        print(label, json.dumps({k: v for k, v in res[label].items() if k != "agents"}, ensure_ascii=False), flush=True)
        if name == "blood" and diverse:
            # selection of the next experiment: 8 known conditions + 2 new geometries
            picks, picks_mean, abst = [], [], 0
            for t in range(10):
                cand = concat(Blood(simulator="real").generate(8, 1, "prediabetes", 9000 + t),
                              Blood(simulator="real", D_range=(3.0, 5.5)).generate(2, 1, "prediabetes", 9500 + t))
                S = candidate_scores(agents, cand)
                choice, _ = colony_select(S, BeeColony(quorum=0.5, seed=t))
                picks_mean.append(int(S.mean(0).argmax()) >= 8)
                if choice is None:
                    abst += 1
                else:
                    picks.append(choice >= 8)
            res["selection"] = {"rounds": 10, "abstentions": abst,
                                "colony_chooses_new_geometry": float(torch.tensor(picks, dtype=torch.float).mean()) if picks else None,
                                "mean_argmax_chooses_new_geometry": float(torch.tensor(picks_mean, dtype=torch.float).mean()),
                                "random": 0.2}
            print("selection", res["selection"], flush=True)
    json.dump(res, open(f"results/colony_{name}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
