"""Figures of the paper, built only from the result files in results/ (no numbers typed by hand).

    python3 paper/figures.py        # writes paper/fig_*.pdf and .png
"""
import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper")
# reference palette (dataviz skill), light mode: categorical slots 1-3, text inks, recessive grid
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})
DOMAINS = [("glucose", "glucose", "Glucose"), ("bloodcos", "blood", "Blood"),
           ("burgers1d", "burgers1d", "Burgers"), ("advdiff1d", "advdiff1d", "Adv.-diff.")]


def load(pattern):
    files = sorted(glob.glob(os.path.join(ROOT, "results", pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    return [json.load(open(f)) for f in files]


def mean(v):
    v = [x for x in v if x is not None and x == x]
    return st.mean(v) if v else float("nan")


def bars(ax, labels, series, ylabel, fmt="{:.2f}", ref=None):
    n = len(series)
    w = 0.8 / n
    for i, (name, color, vals) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(labels))]
        ax.bar(xs, vals, width=w * 0.92, color=color, label=name)
        for x, v in zip(xs, vals):
            if v == 0:
                continue
            ax.annotate(fmt.format(v), (x, v), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if ref is not None:
        ax.axhline(ref, color=TEXT2, lw=1, ls="--")
        ax.annotate(f"requested risk {ref:.2f}", (-0.45, ref), xytext=(0, -9), textcoords="offset points",
                    ha="left", fontsize=7.5, color=TEXT2)


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def fig_h2():
    """Certified coverage on known patients: memory vs colony (exp_composite_rule, confirmatory)."""
    mem, col = [], []
    for tag, _, _ in DOMAINS:
        R = load(f"confirmatory/composite_{tag}_s100*.json")
        mem.append(mean([r["decisions"]["memory"]["per_population"]["known"]["coverage"] for r in R]))
        col.append(mean([r["decisions"]["colony"]["per_population"]["known"]["coverage"] for r in R]))
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    bars(ax, [d[2] for d in DOMAINS], [("Bayesian memory", BLUE, mem), ("Colony (v0.9)", ORANGE, col)],
         "Certified coverage,\nknown patients")
    for j, (m, c) in enumerate(zip(mem, col)):
        if m == 0 and c == 0:
            ax.annotate("never\ncertified", (j, 0), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.5, color=TEXT2)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right")
    save(fig, "fig_h2_coverage")
    return dict(zip([d[2] for d in DOMAINS], zip(mem, col)))


def fig_h3():
    """Risk among accepted predictions on a population with shifted patients (exp_composite_rule)."""
    alone, comp = [], []
    labels = []
    for tag, _, lab in DOMAINS[:2]:
        R = load(f"confirmatory/composite_{tag}_s100*.json")
        alone.append(mean([r["decisions"]["memory"]["mixture"]["selective_risk"] for r in R]))
        comp.append(mean([r["decisions"]["composite"]["mixture"]["selective_risk"] for r in R]))
        labels.append(lab)
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    bars(ax, labels, [("Certificate alone", ORANGE, alone), ("Composite rule", BLUE, comp)],
         "Failures among accepted,\nmixed population", ref=0.10)
    ax.set_ylim(0, max(alone) * 1.35)
    ax.legend(loc="upper right")
    save(fig, "fig_h3_composite")
    return dict(zip(labels, zip(alone, comp)))


def fig_real():
    """Real patients (CGMacros, exploratory): error vs number of the patient's meals given as context."""
    R = load("real_cgmacros_s*.json")
    A = [r["bases"]["fno"]["adaptation"] for r in R]
    ks = [0, 2, 5]
    get = lambda m, k: mean([a[m][f"k={k}"]["scalars_MAE"] for a in A if f"k={k}" in a[m]])
    mem = [get("bayesian_memory", k) for k in ks]
    pat = [float("nan"), get("patient_mean", 2), get("patient_mean", 5)]
    ft = [get("base", 0), get("tuned_finetune", 2), get("tuned_finetune", 5)]
    pop = [get("population_mean", k) for k in ks]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    for name, color, ys, ls in (("Bayesian memory (FNO base)", BLUE, mem, "-"),
                                ("Tuned fine-tuning (FNO base)", AQUA, ft, "-"),
                                ("Patient's own mean", ORANGE, pat, "-"),
                                ("Population mean", TEXT2, pop, "--")):
        ax.plot(ks, ys, color=color, lw=2, ls=ls, marker="o", ms=4.5, label=name)
    ax.set_xticks(ks)
    ax.set_xlabel("Meals of the patient given as context (k)")
    ax.set_ylabel("Mean absolute error\n(2-h glucose and iAUC)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5)
    save(fig, "fig_real_cgmacros")
    return {"memory": mem, "patient_mean": pat, "finetune": ft, "population": pop}


if __name__ == "__main__":
    print("H2", fig_h2())
    print("H3", fig_h3())
    print("real", fig_real())
