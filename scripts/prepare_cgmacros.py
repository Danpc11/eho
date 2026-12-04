"""Real meal responses from CGMacros (PhysioNet, v1.0.0) in the format of the glucose domain (v0.12).

CGMacros (Das et al.; open access, CC BY-NC-SA 4.0) has 45 adults (15 without diabetes, 16 with prediabetes,
14 with type 2 diabetes by HbA1c) who wore two CGMs for ~10 days and logged their meals with macronutrients.
Download it yourself from https://physionet.org/content/cgmacros/1.0.0/ and keep it OUTSIDE this repository:
the license does not allow redistribution under other terms, so neither the data nor files derived from them
are versioned here.

Each participant is an episode; each meal is a sample, kept only if
  - it has at least 10 g of carbohydrates (amount eaten = logged x "Amount Consumed" / 100),
  - no other meal or snack is logged in the next 240 min, and
  - the Dexcom G6 has readings covering at least 90 % of those 240 min.
The Dexcom curve is linearly interpolated at 0, 5, ..., 240 min after the meal. Same outputs, tokens and
conditions as eho/domains/glucose.py:
  scalars  glucose at 120 min [mmol/L], incremental AUC over 0-2 h above the value at the meal [mmol/L x h]
  fields   the 0-4 h curve [mmol/L]
  cond     carbohydrates, meal speed, fasting glucose (laboratory, day 1) and body weight
The "speed" of a real meal is not measured. It is approximated from its composition (fat, fiber and protein
slow gastric emptying): r = (fat + fiber + protein / 2) / (carbs + fat + fiber + protein / 2), speed = 1.4 - 0.8 r.
This is an ASSUMPTION of this script, not a measurement.

One file per group (healthy, prediabetes, t2d, by HbA1c < 5.7, 5.7-6.4, > 6.4 %), loadable with the
from_file domain:

    python3 scripts/prepare_cgmacros.py /path/to/CGMacros  /path/outside/the/repo
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

MG_PER_MMOL, EVERY, T_END = 18.016, 5.0, 240.0


def group(a1c: float) -> str:
    return "healthy" if a1c < 5.7 else ("prediabetes" if a1c <= 6.4 else "t2d")


def meal_curves(d: pd.DataFrame, min_carbs=10.0, window=T_END, coverage=0.9):
    d = d.copy()
    d["t"] = pd.to_datetime(d["Timestamp"])
    meals = d[d["Meal Type"].notna()].sort_values("t")
    cgm = d[d["Dexcom GL"].notna()]
    tc = (cgm["t"] - d["t"].min()).dt.total_seconds().to_numpy() / 60.0
    gc = cgm["Dexcom GL"].to_numpy(float)
    times = meals["t"].to_list()
    grid = np.arange(0.0, window + EVERY / 2, EVERY)
    out = []
    for i, (_, r) in enumerate(meals.iterrows()):
        frac = float(r.get("Amount Consumed ", 100.0)) / 100.0 if pd.notna(r.get("Amount Consumed ")) else 1.0
        num = lambda key: float(r[key]) if pd.notna(r[key]) else 0.0    # an unlogged macronutrient counts as 0
        carbs, fat, prot, fib = (num(key) * frac for key in ("Carbs", "Fat", "Protein", "Fiber"))
        if not np.isfinite(carbs) or carbs < min_carbs:
            continue
        if i + 1 < len(times) and (times[i + 1] - r["t"]).total_seconds() / 60.0 <= window:
            continue
        t0 = (r["t"] - d["t"].min()).total_seconds() / 60.0
        inside = (tc >= t0) & (tc <= t0 + window)
        if inside.sum() * 5.0 < coverage * window or tc.min() > t0 or tc.max() < t0 + window:
            continue
        G = np.interp(t0 + grid, tc, gc) / MG_PER_MMOL
        slow = fat + fib + prot / 2
        speed = 1.4 - 0.8 * slow / max(carbs + slow, 1e-6)
        out.append((G, carbs, speed))
    return out


def main(src, dst):
    bio = pd.read_csv(os.path.join(src, "bio.csv")).set_index("subject")
    per = {"healthy": [], "prediabetes": [], "t2d": []}
    for f in sorted(glob.glob(os.path.join(src, "CGMacros-0*", "CGMacros-0*.csv"))):
        sid = int(os.path.basename(f)[9:12])
        b = bio.loc[sid]
        meals = meal_curves(pd.read_csv(f))
        if len(meals) < 3:
            continue
        per[group(float(b["A1c PDL (Lab)"]))].append((sid, b, meals))
    os.makedirs(dst, exist_ok=True)
    i2h = int(round(120.0 / EVERY))
    for reg, rows in per.items():
        P, C, F, S, E, SUB = [], [], [], [], [], []
        for e, (sid, b, meals) in enumerate(rows):
            Gb, BW = float(b["Fasting GLU - PDL (Lab)"]), float(b["Body weight "]) * 0.45359237
            for G, carbs, speed in meals:
                t = np.arange(G.size) * EVERY
                inc = np.clip(G[: i2h + 1] - G[0], 0, None)
                iauc = (inc[1:] + inc[:-1]).sum() * 0.5 * EVERY / 60.0
                P.append(np.stack([t / T_END, np.exp(-t / 30.0) * (carbs - 70.0) / 30.0], -1))
                C.append([(carbs - 70.0) / 30.0, (speed - 1.0) / 0.25, (Gb - 125.0) / 35.0, (BW - 78.0) / 12.0])
                F.append(G[:, None])
                S.append([G[i2h], iauc])
                E.append(e)
                SUB.append(sid)
        ds = {"points": torch.tensor(np.array(P), dtype=torch.float32), "cond": torch.tensor(C, dtype=torch.float32),
              "fields": torch.tensor(np.array(F), dtype=torch.float32), "scalars": torch.tensor(S, dtype=torch.float32),
              "episode": torch.tensor(E), "subject": torch.tensor(SUB), "meta": {"source": "CGMacros 1.0.0"}}
        torch.save(ds, os.path.join(dst, f"cgmacros_{reg}.pt"))
        print(f"{reg}: {len(rows)} participants, {len(S)} meals")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
