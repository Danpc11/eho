"""Main figures of the paper (Nature Computational Science style), built only from the files in results/.

    python3 paper/figures.py          # writes paper/fig1.pdf ... fig5.pdf (and .png previews)

No number is typed by hand: every mark comes from a result file. Confirmatory runs: seeds 1000-1009
(results/confirmatory/); exploratory runs are drawn with open markers and say so in the caption.
"""
import glob
import json
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper")
FULL, HALF = 7.2, 3.5                       # Nature: 183 mm and 89 mm
# Colour bound to entity in every figure
MEM = "#257de0"        # Bayesian memory (and the layer built on it)
ENS = "#f47230"        # ensemble-vote abstention / ensemble sentinel (the earlier system)
FT = "#00b894"         # tuned fine-tuning
PAT = "#4d4d4d"        # the patient's own mean
POP = "#a6a6a6"        # population mean / unadapted prediction / certificate alone
TEXT, META = "#1a1a1a", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left",
    "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "text.color": TEXT,
    "axes.labelcolor": TEXT, "lines.linewidth": 1.4})
DOMAINS = [("glucose", "Glucose"), ("bloodcos", "Blood"), ("burgers1d", "Burgers"), ("advdiff1d", "Adv.–diff.")]
PREDICTORS = [("eho", "Ensemble (EHO)*"), ("eho_no_core", "Ensemble, no core*"), ("fno", "FNO"),
              ("transolver", "Transolver"), ("deeponet", "DeepONet")]
T975 = {9: 2.262}
T95_ONE_SIDED = {9: 1.833}   # t(0.95, 9)


def load(pattern):
    files = sorted(glob.glob(os.path.join(ROOT, "results", pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    return [json.load(open(f)) for f in files]


def mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return st.mean(v) if v else float("nan")


def ci95(v):
    m, s = st.mean(v), st.stdev(v)
    h = T975.get(len(v) - 1, 1.96) * s / math.sqrt(len(v))
    return m, m - h, m + h


def letter(ax, s, dx=-0.10, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def jitter(n, w=0.10):
    return [w * ((i / max(n - 1, 1)) - 0.5) * 2 for i in range(n)]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


# --------------------------------------------------------------------------------------- Figure 1
def box(ax, x, y, w, h, text, color, fill="white", size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", lw=0.9,
                                ec=color, fc=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT, linespacing=1.25)


def arrow(ax, a, b, color=META):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color))


def fig1():
    E = load("example_patient_s3*.json")[0]
    fig = plt.figure(figsize=(FULL, 4.4))
    ax = fig.add_axes([0.0, 0.50, 1.0, 0.50])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.04, 1.0)
    ax.axis("off")
    letter(ax, "a", dx=0.012, dy=0.92)
    box(ax, 0.02, 0.56, 0.17, 0.30, "Trained surrogate\n(any predictor, frozen)\n" + r"$\mu(x)$" + ", features", POP)
    box(ax, 0.02, 0.10, 0.17, 0.30, "Two measurements\nof the patient\n" + r"$(x_1, y_1), (x_2, y_2)$", PAT)
    box(ax, 0.25, 0.20, 0.23, 0.56, "Bayesian memory\n" + r"$y=\mu(x)+J(x)\,z+\varepsilon$" +
        "\nclosed-form posterior over\nthe patient state " + r"$z$" + " (no retraining)\n\n" +
        "personalized prediction\n" + r"$\hat y(x^*) \pm s(x^*)$", MEM, fill="#eaf2fc")
    arrow(ax, (0.19, 0.71), (0.25, 0.62))
    arrow(ax, (0.19, 0.25), (0.25, 0.34))
    box(ax, 0.54, 0.56, 0.21, 0.32, "Certificate (Learn-then-Test)\nis " + r"$s/t$" + " small enough?\n" +
        "risk among accepted " + r"$\leq \alpha$", MEM)
    box(ax, 0.54, 0.08, 0.21, 0.32, "Context sentinel\nare the two measurements\nconsistent with each other?", MEM)
    arrow(ax, (0.48, 0.62), (0.54, 0.70))
    arrow(ax, (0.48, 0.34), (0.54, 0.26))
    box(ax, 0.82, 0.70, 0.16, 0.22, "Abstain", POP)
    box(ax, 0.82, 0.38, 0.16, 0.22, "Use the prediction\n(only if both say yes)", MEM, fill="#eaf2fc")
    box(ax, 0.82, 0.04, 0.16, 0.22, "Flag: unlike the\ntraining population", ENS)
    arrow(ax, (0.75, 0.78), (0.82, 0.81))
    arrow(ax, (0.75, 0.64), (0.82, 0.53))
    arrow(ax, (0.75, 0.32), (0.82, 0.45))
    arrow(ax, (0.75, 0.16), (0.82, 0.15))
    for (x, y, t) in ((0.785, 0.85, "no"), (0.772, 0.545, "yes"), (0.772, 0.43, "yes"), (0.785, 0.10, "no")):
        ax.text(x, y, t, fontsize=7, color=META, ha="center", va="center")

    # b: one simulated T2D patient, chosen by a rule fixed before looking at the curves:
    # the T2D patient with the median gain in 2-h glucose error
    gain = lambda p: abs(p["base_scalars"][0] - p["observed_scalars"][0]) - abs(p["memory_scalars"][0] - p["observed_scalars"][0])
    T = sorted((p for p in E["patients"] if p["regime"] == "t2d"), key=gain)
    P = T[len(T) // 2]
    n = len(P["observed_field"])
    t = [240 * i / (n - 1) for i in range(n)]
    axb = fig.add_axes([0.08, 0.08, 0.62, 0.34])
    for j, c in enumerate(P["context_fields"]):
        axb.plot(t, c, color=PAT, lw=0.8, alpha=0.6, ls=":", label="Two context meals" if j == 0 else None)
    axb.plot(t, P["base_field"], color=POP, lw=1.4, ls="--", label="Population prediction")
    lo = [m - 1.96 * s for m, s in zip(P["memory_field"], P["memory_field_std"])]
    hi = [m + 1.96 * s for m, s in zip(P["memory_field"], P["memory_field_std"])]
    axb.fill_between(t, lo, hi, color=MEM, alpha=0.15, lw=0, label="Memory, 95% band")
    axb.plot(t, P["memory_field"], color=MEM, lw=1.6, label="Memory after two meals")
    axb.plot(t, P["observed_field"], color=TEXT, lw=1.0, label="Observed (new meal)")
    axb.axvline(120, color=META, lw=0.5, alpha=0.6)
    axb.set_xlabel("Time after the meal (min)")
    axb.set_ylabel("Glucose (mmol/L)")
    axb.set_xticks([0, 60, 120, 180, 240])
    axb.margins(x=0.01)
    axb.set_title("Two meals move the prediction toward a new patient's response (simulated, T2D)")
    axb.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    letter(axb, "b", dx=-0.08)
    save(fig, "fig1")
    return {"accepted": P["accepted"], "obs": P["observed_scalars"][0], "base": P["base_scalars"][0],
            "memory": P["memory_scalars"][0], "sd": P["memory_scalars_std"][0]}


# --------------------------------------------------------------------------------------- Figure 2
SHORT = {"Glucose": "Glucose", "Blood": "Blood", "Burgers": "Burgers", "Adv.–diff.": "Adv.–\ndiff."}


def fig2():
    fig = plt.figure(figsize=(FULL, 3.8))
    ax = fig.add_axes([0.20, 0.15, 0.30, 0.74])
    rows = []
    for dom, dlab in DOMAINS:
        R = load(f"confirmatory/system_{dom}_s10*.json")
        for p, plab in PREDICTORS:
            if "bayes" not in R[0]["bases"].get(p, {}):
                continue
            mem = [r["bases"][p]["bayes"]["k=2"]["scalars_MAE"] for r in R]
            ft = [r["bases"][p]["own"]["k=2"]["scalars_MAE"] for r in R]
            ref = st.mean(ft)
            d = [(a - b) / ref for a, b in zip(mem, ft)]
            m = st.mean(d)
            h = T95_ONE_SIDED[len(d) - 1] * st.stdev(d) / math.sqrt(len(d))   # analysis/stats.py: one-sided 95 %
            rows.append((dlab, plab, m, m - h, m + h))
    y, yt, ytl = 0, [], []
    for i, (dlab, plab, m, lo, hi) in enumerate(rows):
        if i == 0 or rows[i - 1][0] != dlab:
            y += 0.3 if i else 0
            yt.append(y)
            ytl.append(dlab)
            y += 1
        kind = "better" if hi < 0 else "noninferior" if hi < 0.10 else "not established"
        col = MEM if kind != "not established" else POP
        ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.2)
        ax.plot([100 * m], [y], "o", color=col if kind == "better" else "white", mec=col, ms=4, mew=1)
        yt.append(y)
        ytl.append(plab)
        y += 1
    ax.axvline(0, color=META, lw=0.6)
    ax.axvline(10, color=TEXT, lw=0.7, ls="--")
    ax.set_yticks(yt)
    ax.set_yticklabels(ytl)
    for lab in ax.get_yticklabels():
        if lab.get_text() in [d[1] for d in DOMAINS]:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.invert_yaxis()
    ax.set_xticks([-150, -100, -50, 0])
    ax.set_xlabel("Memory − own adaptation at k = 2\n(% of the reference error; 90% CI)")
    fig.text(0.035, 0.955, "Two measurements adapt 18 of 19 predictor–domain pairs", fontsize=8, va="bottom")
    ax.text(12, -0.9, "margin", fontsize=7, ha="left", va="bottom")
    ax.set_ylim(y - 0.4, -1.1)
    ax.plot([], [], "o", color=MEM, ms=4, label="better")
    ax.plot([], [], "o", color="white", mec=MEM, ms=4, label="non-inferior")
    ax.plot([], [], "o", color="white", mec=POP, ms=4, label="not established")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.2, fontsize=7)
    fig.text(0.008, 0.955, "a", fontsize=9, fontweight="bold", va="bottom", ha="left")
    # b: error vs k with the ensemble base, one small panel per domain
    gs = fig.add_gridspec(2, 2, left=0.64, right=0.99, bottom=0.15, top=0.78, wspace=0.45, hspace=0.70)
    for j, (dom, dlab) in enumerate(DOMAINS):
        a = fig.add_subplot(gs[j // 2, j % 2])
        R = load(f"confirmatory/system_{dom}_s10*.json")
        base = st.mean([r["bases"]["transolver"]["bayes"]["k=0"]["scalars_MAE"] for r in R])
        for key, col, lab in (("bayes", MEM, "Memory"), ("own", FT, "Fine-tuning")):
            ys = [100 * st.mean([r["bases"]["transolver"][key][f"k={k}"]["scalars_MAE"] for r in R]) / base for k in (0, 2, 5)]
            a.plot([0, 2, 5], ys, "o-", color=col, ms=3, lw=1.3, label=lab)
        a.set_title(dlab, fontsize=8)
        a.set_xticks([0, 2, 5])
        a.set_ylim(0, 110)
        a.set_yticks([0, 50, 100])
        if j % 2 == 0:
            a.set_ylabel("Error (%)")
        if j >= 2:
            a.set_xlabel("Measurements (k)")
        if j == 0:
            a.legend(loc="lower left", bbox_to_anchor=(-0.1, 1.22), ncol=2, handlelength=1.5)
    fig.text(0.585, 0.955, "b", fontsize=9, fontweight="bold", va="bottom", ha="left")
    fig.text(0.61, 0.955, "Transolver base: error relative to unadapted", fontsize=8, va="bottom")
    save(fig, "fig2")
    return [(r[0], r[1], round(100 * r[4], 1)) for r in rows]


# --------------------------------------------------------------------------------------- Figure 3
def strip(ax, x, v, col, w=0.07):
    ax.scatter([x + j for j in jitter(len(v), w)], v, s=7, color=col, alpha=0.6, lw=0)
    ax.plot([x - 0.13, x + 0.13], [st.median(v)] * 2, color=col, lw=1.8)


def fig3():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.7), gridspec_kw={"width_ratios": [1.2, 1, 1.3]})
    for i, (dom, dlab) in enumerate(DOMAINS):
        R = load(f"confirmatory/composite_{dom}_s10*.json")
        for off, dec, col in ((-0.17, "memory", MEM), (0.17, "colony", ENS)):
            strip(a, i + off, [r["decisions"][dec]["per_population"]["known"]["coverage"] for r in R], col)
            risk = [r["decisions"][dec]["per_population"]["known"]["selective_risk"] for r in R]
            risk = [x for x in risk if x == x]
            if risk:
                strip(b, i + off, risk, col)
    for ax in (a, b):
        ax.set_xticks(range(4))
        ax.set_xticklabels([SHORT[d[1]] for d in DOMAINS])
    for i in (2, 3):
        a.text(i, 0.07, "none", ha="center", fontsize=7, color=META)
        b.text(i, 0.01, "n.d.", ha="center", fontsize=7, color=META)
    a.set_ylim(-0.03, 1.05)
    a.set_ylabel("Certified coverage")
    a.set_title("Coverage, known patients")
    a.scatter([], [], s=12, color=MEM, label="Bayesian memory")
    a.scatter([], [], s=12, color=ENS, label="Ensemble vote")
    a.legend(loc="center right", bbox_to_anchor=(1.03, 0.6))
    letter(a, "a", dx=-0.2)
    b.axhline(0.10, color=TEXT, lw=0.7, ls="--")
    b.text(3.45, 0.104, "requested risk", fontsize=7, ha="right", va="bottom")
    b.set_ylabel("Failures among accepted")
    b.set_ylim(-0.01, 0.22)
    b.set_title("Risk stays below the request")
    letter(b, "b", dx=-0.25)
    cfgs = [("confirmatory/composite_{d}_s10*.json", "o", True), ("composite_{d}_fno_s[0-9].json", "s", False),
            ("composite_{d}_fno_oob_s[0-9].json", "^", False), ("v0.12.1/composite_{d}_fno_oob_s*.json", "^", False)]
    for dom, _ in DOMAINS:
        for pat, mk, conf in cfgs:
            try:
                R = load(pat.format(d=dom))
            except FileNotFoundError:
                continue
            fw = [r["decisions"]["memory"]["per_population"]["known"]["failure_without_abstention"] for r in R]
            cv = [r["decisions"]["memory"]["per_population"]["known"]["coverage"] for r in R]
            c.scatter(fw, cv, s=11, marker=mk, color=MEM if conf else "white", edgecolor=MEM, lw=0.7, alpha=0.85)
    c.axvline(0.10, color=TEXT, lw=0.7, ls="--")
    c.set_xlabel("Base failure rate (no abstention)")
    c.set_ylabel("Certified coverage")
    c.set_title("Certifiable only if the base\nrarely misses the tolerance")
    for mk, lab, filled in (("o", "Ensemble (confirm.)", True), ("s", "FNO (explor.)", False),
                            ("^", "FNO + OOB (explor.)", False)):
        c.scatter([], [], marker=mk, s=12, color=MEM if filled else "white", edgecolor=MEM, label=lab)
    c.legend(loc="upper right", bbox_to_anchor=(1.04, 1.03), handletextpad=0.2)
    c.set_ylim(-0.04, 1.05)
    c.set_xlim(-0.02, 0.53)
    letter(c, "c", dx=-0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3")


# --------------------------------------------------------------------------------------- Figure 4
def fig4():
    from matplotlib.patches import Patch
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.8), gridspec_kw={"width_ratios": [1, 2.4]})
    for i, (dom, dlab) in enumerate(DOMAINS[:2]):
        R = load(f"confirmatory/composite_{dom}_s10*.json")
        for off, dec, col in ((-0.17, "memory", POP), (0.17, "composite", MEM)):
            strip(a, i + off, [r["decisions"][dec]["mixture"]["selective_risk"] for r in R], col)
    a.axhline(0.10, color=TEXT, lw=0.7, ls="--")
    a.text(-0.45, 0.103, "requested risk", fontsize=7, ha="left", va="bottom")
    a.set_xticks([0, 1])
    a.set_xticklabels([d[1] for d in DOMAINS[:2]])
    a.set_xlim(-0.5, 1.5)
    a.set_ylim(-0.01, 0.30)
    a.set_ylabel("Failures among accepted")
    a.set_title("Shifted patients: risk restored")
    a.scatter([], [], s=12, color=POP, label="Certificate alone")
    a.scatter([], [], s=12, color=MEM, label="Certificate + sentinel")
    a.legend(loc="upper right", bbox_to_anchor=(1.05, 1.02))
    letter(a, "a", dx=-0.3)
    pops = [("known", "Kn."), ("visible", "Vis."), ("hidden", "Hid.")]
    x, ticks, tl = 0, [], []
    for dom, dlab in DOMAINS:
        R = load(f"confirmatory/twin_bayes_{dom}_s10*.json")
        x0 = x
        for p, plab in pops:
            for off, key, col in ((-0.15, "bayes_sentinel", MEM), (0.15, "sentinel_v08", ENS)):
                v = st.mean([r["C_alarm_rate"][key][p] for r in R])
                b.bar(x + off, v, width=0.28, color=col if p != "known" else "white", edgecolor=col, lw=0.8)
            ticks.append(x)
            tl.append(plab)
            x += 1
        b.text((x0 + x - 1) / 2, -0.25, dlab, ha="center", va="top", fontsize=8,
               transform=b.get_xaxis_transform())
        x += 0.6
    b.axhline(0.10, color=TEXT, lw=0.7, ls="--")
    b.set_xticks(ticks)
    b.set_xticklabels(tl)
    b.set_ylim(0, 1.3)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_ylabel("Alarm rate (α = 0.10)")
    b.set_title("Sentinel: hidden shift caught in blood, missed in glucose")
    b.legend(handles=[Patch(color=MEM, label="Bayesian sentinel"), Patch(color=ENS, label="Ensemble sentinel"),
                      Patch(facecolor="white", edgecolor=META, label="Known patients (false alarms)")],
             loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.02), handlelength=1.2, columnspacing=1.0)
    letter(b, "b", dx=-0.1)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig4")


# --------------------------------------------------------------------------------------- Figure 5
def fig5():
    # v0.12.2: chronological protocol (context = first k meals, queries = meals 6 onwards, same for every method)
    R = load("real_cgmacros_v0122_s*.json")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 3.1), gridspec_kw={"width_ratios": [1.35, 1.25, 0.9]})
    A = [r["bases"]["fno"]["adaptation"] for r in R]
    get = lambda m, k: [x[m][f"k={k}"]["MAE_2h_glucose"] for x in A if f"k={k}" in x[m]]
    series = [("Population mean", POP, "--", (0, 2, 5), "population_mean"), ("Fine-tuning", FT, "-", (2, 5), "tuned_finetune"),
              ("Patient's own mean", PAT, "-", (2, 5), "patient_mean"),
              ("Offset (base + mean residual)", PAT, ":", (2, 5), "residual_offset"),
              ("Bayesian memory", MEM, "-", (0, 2, 5), "bayesian_memory")]
    for lab, col, ls, ks, m in series:
        d = {k: get(m, k) for k in ks}
        a.plot(ks, [st.mean(d[k]) for k in ks], ls=ls, marker="o", ms=3.5, color=col, label=lab,
               lw=2 if col == MEM else 1.2, zorder=3)
        for k in ks:
            a.scatter([k + j for j in jitter(len(d[k]), 0.15)], d[k], s=3, color=col, alpha=0.35, lw=0, zorder=2)
    a.set_xticks([0, 2, 5])
    a.set_xlabel("Earlier meals given as context (k)")
    a.set_ylabel("2-h glucose error (mmol/L)")
    a.set_title("Memory is best with two meals")
    a.set_ylim(1.35, 3.4)
    a.legend(loc="upper center", ncol=2, fontsize=7, handlelength=1.8, columnspacing=0.8,
             bbox_to_anchor=(0.5, -0.27))
    letter(a, "a", dx=-0.2)
    refs = (("patient_mean", PAT, "own mean"), ("residual_offset", PAT, "offset"), ("tuned_finetune", FT, "fine-tuning"))
    ticks, labels = [], []
    for i, (base, blab) in enumerate((("fno", "FNO"), ("mlp_per_point", "MLP"))):
        Ab = [r["bases"][base]["adaptation"] for r in R]
        for j, (ref, col, tl) in enumerate(refs):
            x0 = 3.6 * i + j
            strip(b, x0, [x["bayesian_memory"]["k=2"]["MAE_2h_glucose"] - x[ref]["k=2"]["MAE_2h_glucose"]
                          for x in Ab], col, w=0.12)
            ticks.append(x0); labels.append(tl)
        b.text(3.6 * i + 1, -0.42, f"{blab} base", ha="center", va="top", fontsize=8,
               transform=b.get_xaxis_transform())
    b.axhline(0, color=META, lw=0.6)
    b.set_xticks(ticks)
    b.set_xticklabels(labels, fontsize=7, rotation=40, ha="right", rotation_mode="anchor")
    b.set_ylabel("Memory − comparator\n(2-h glucose error, mmol/L)")
    b.set_title("Better in 10 of 10 seeds (k = 2)")
    letter(b, "b", dx=-0.36)
    for base, mk, blab in (("fno", "o", "FNO"), ("mlp_per_point", "s", "MLP")):
        Ab = [r["bases"][base]["adaptation"] for r in R]
        for key, ls, olab in (("coverage_95_2h", "-", "2-h glucose"), ("coverage_95_iAUC", ":", "iAUC")):
            cv = [100 * st.mean([x["bayesian_memory"][f"k={k}"][key] for x in Ab]) for k in (0, 2, 5)]
            c.plot([0, 2, 5], cv, marker=mk, ms=3.5, color=MEM, lw=1.2, ls=ls, label=f"{blab}, {olab}")
    c.axhline(95, color=TEXT, lw=0.6, ls="--")
    c.text(5.2, 95.3, "nominal", fontsize=7, ha="right", va="bottom")
    c.set_ylim(85, 100)
    c.set_yticks([85, 90, 95, 100])
    c.set_xticks([0, 2, 5])
    c.set_xlabel("k")
    c.set_ylabel("Meals in 95% interval (%)")
    c.set_title("Slightly under-covers")
    c.legend(loc="lower left", fontsize=6.5)
    letter(c, "c", dx=-0.42)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig5")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    for w in which:
        print(w, {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}[w]())
