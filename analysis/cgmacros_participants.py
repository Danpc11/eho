"""CGMacros, comparison over PARTICIPANTS pooled across seeds (v0.12.3, exploratory).

Reads the per-participant 2-h glucose errors that experiments/exp_real_cgmacros.py writes to
runs/cgmacros_participants/<base>_s<seed>.json (outside version control: derived real data), averages each
participant's error over the seeds, and compares the memory with every other method by a paired percentile
bootstrap over the 45 participants. Writes only aggregates to results/real_cgmacros_v0123_participants.json.

    python3 analysis/cgmacros_participants.py [runs/cgmacros_participants]
"""
import glob
import json
import os
import re
import sys

import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "runs/cgmacros_participants"
OUT = os.path.join(os.environ.get("EHO_RESULTS", "results"), "real_cgmacros_v0123_participants.json")
REF = "bayesian_memory"


def main(B=10000):
    files = sorted(glob.glob(os.path.join(SRC, "*_s*.json")))
    if not files:
        sys.exit(f"no files in {SRC}: run experiments/exp_real_cgmacros.py first")
    per_base = {}
    for f in files:
        base, seed = re.match(r"(.+)_s(\d+)\.json$", os.path.basename(f)).groups()
        per_base.setdefault(base, {})[int(seed)] = json.load(open(f))
    rng = np.random.default_rng(0)
    out = {"data": "CGMacros 1.0.0 (exploratory)", "unit": "participant (error averaged over seeds)",
           "metric": "MAE of 2-h glucose, mmol/L; difference = comparator - memory (positive: memory better)",
           "bootstrap": B, "bases": {}}
    for base, seeds in sorted(per_base.items()):
        keys = sorted(set.intersection(*(set(v) for v in seeds.values())))
        mean = {}
        for key in keys:
            ids = sorted(set.intersection(*(set(seeds[s][key]) for s in seeds)))
            mean[key] = {i: float(np.mean([seeds[s][key][i] for s in seeds])) for i in ids}
        res = {"seeds": sorted(seeds), "methods": {}}
        for key, vals in mean.items():
            method, k = key.split("|")
            row = {"n_participants": len(vals), "mean_error": float(np.mean(list(vals.values())))}
            ref = mean.get(f"{REF}|{k}")
            if ref is not None and method != REF:
                ids = sorted(set(vals) & set(ref))
                d = np.array([vals[i] - ref[i] for i in ids])
                bs = d[rng.integers(0, d.size, (B, d.size))].mean(1)
                row.update({"difference_vs_memory": float(d.mean()),
                            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                            "participants_memory_better": int((d > 0).sum())})
            res["methods"][key] = row
        out["bases"][base] = res
    json.dump(out, open(OUT, "w"), indent=1)
    for base, res in out["bases"].items():
        for key, row in sorted(res["methods"].items()):
            if "ci95" in row:
                print(f"{base:16s} {key:26s} error {row['mean_error']:.3f}  diff {row['difference_vs_memory']:+.3f} "
                      f"[{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}]  memory better in "
                      f"{row['participants_memory_better']}/{row['n_participants']}")


if __name__ == "__main__":
    main()
