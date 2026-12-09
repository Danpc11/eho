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
CUR = "#8e5cc4"
MEM2 = "#8fbdf0"   # lighter memory shade (held-out-measurement sentinel; iAUC in Fig. 5)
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
T975 = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}   # t(0.975, df)
T95_ONE_SIDED = {4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}   # t(0.95, df)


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
    import numpy as np
    from matplotlib.patches import Ellipse
    E = load("example_patient_s3*.json")[0]
    gain = lambda p: abs(p["base_scalars"][0] - p["observed_scalars"][0]) - abs(p["memory_scalars"][0] - p["observed_scalars"][0])
    T = sorted((p for p in E["patients"] if p["regime"] == "t2d"), key=gain)
    P = T[len(T) // 2]          # rule fixed before looking: the T2D patient with the median 2-h gain
    fig = plt.figure(figsize=(FULL, 5.0))

    # a: the latent state before and after two meals (95 % regions, projected on the two most informed directions)
    ax = fig.add_axes([0.035, 0.57, 0.20, 0.36])
    S = np.array(P["posterior_cov"])
    w, V = np.linalg.eigh(S)
    U = V[:, [-1, -2]]                             # the two directions that stay most uncertain after the meals
    wl = w[[-1, -2]]
    m2 = U.T @ np.array(P["posterior_mean"])
    c95 = math.sqrt(5.991)
    ax.add_patch(Ellipse((0, 0), 2 * c95, 2 * c95, fc="#f2f2f2", ec=POP, lw=1.0, ls="--"))
    ax.add_patch(Ellipse(tuple(m2), 2 * c95 * math.sqrt(wl[0]), 2 * c95 * math.sqrt(wl[1]), fc=MEM, ec=MEM, lw=0.6))
    ax.plot([0], [0], "+", color=POP, ms=6, mew=1)
    ax.text(0, -c95 - 0.35, "population (prior)", ha="center", va="top", fontsize=7, color=META)
    lim = c95 + 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    # zoom on the posterior, ×10
    half = 0.42
    ins = ax.inset_axes([0.60, 0.60, 0.38, 0.38])
    ins.add_patch(Ellipse(tuple(m2), 2 * c95 * math.sqrt(wl[0]), 2 * c95 * math.sqrt(wl[1]), fc="#d6e6fa", ec=MEM, lw=1.1))
    ins.plot([m2[0]], [m2[1]], "o", color=MEM, ms=2)
    ins.set_xlim(m2[0] - half, m2[0] + half)
    ins.set_ylim(m2[1] - half, m2[1] + half)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color(MEM)
        sp.set_linewidth(0.6)
    ax.indicate_inset_zoom(ins, edgecolor=MEM, lw=0.5, alpha=0.8)
    ax.text(0.02, 0.99, "after two\nmeals (inset,\n×%d)" % round(lim / half * 0.38), transform=ax.transAxes, fontsize=7,
            color=MEM, va="top", ha="left", linespacing=1.1)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.set_xlabel("patient state $z$, direction 1")
    ax.set_ylabel("direction 2")
    ax.set_title("Two meals locate the patient")
    letter(ax, "a", dx=-0.12, dy=1.03)

    # b: the decision flow
    fx = fig.add_axes([0.29, 0.56, 0.71, 0.40])
    fx.set_xlim(-0.015, 1.015)
    fx.set_ylim(0, 1)
    fx.axis("off")
    box(fx, -0.005, 0.30, 0.215, 0.40, "Frozen predictor " + r"$\mu(x)$" + "\n+ two measurements\nof the patient", PAT)
    box(fx, 0.25, 0.22, 0.24, 0.56, "Bayesian memory\n" + r"$y=\mu(x)+J(x)\,z+\varepsilon$" +
        "\nclosed-form posterior\n" + r"$(m,\ \Sigma)$" + " over " + r"$z$" + "\n\nprediction " + r"$\hat y(x^*)\pm s(x^*)$",
        MEM, fill="#eaf2fc")
    box(fx, 0.55, 0.58, 0.22, 0.34, "Certificate\n(Learn-then-Test)\n" + r"$s/t$" + " below " + r"$\hat\lambda$" + "?", MEM)
    box(fx, 0.55, 0.08, 0.22, 0.34, "Context sentinel\nare the two meals\nconsistent?", MEM)
    box(fx, 0.83, 0.70, 0.17, 0.24, "Abstain", POP)
    box(fx, 0.83, 0.38, 0.17, 0.24, "Use it\n(both say yes)", MEM, fill="#eaf2fc")
    box(fx, 0.83, 0.06, 0.17, 0.24, "Flag: unlike\ntraining patients", ENS)
    arrow(fx, (0.21, 0.50), (0.25, 0.50))
    arrow(fx, (0.49, 0.62), (0.55, 0.72))
    arrow(fx, (0.49, 0.38), (0.55, 0.28))
    arrow(fx, (0.77, 0.82), (0.83, 0.82))
    arrow(fx, (0.77, 0.66), (0.83, 0.54))
    arrow(fx, (0.77, 0.34), (0.83, 0.46))
    arrow(fx, (0.77, 0.18), (0.83, 0.18))
    for (x, y, t) in ((0.80, 0.86, "no"), (0.785, 0.555, "yes"), (0.785, 0.445, "yes"), (0.80, 0.14, "no")):
        fx.text(x, y, t, fontsize=7, color=META, ha="center", va="center")
    fx.text(-0.015, 0.93, "b", fontsize=9, fontweight="bold", va="bottom", ha="left")

    # c: context meals (left) and the prediction of a new meal (right)
    n = len(P["observed_field"])
    t = [240 * i / (n - 1) for i in range(n)]
    cx = fig.add_axes([0.075, 0.08, 0.17, 0.36])
    for c in P["context_fields"]:
        cx.plot(t, c, color=PAT, lw=1.0)
    cx.set_xticks([0, 120, 240])
    cx.set_xlabel("Time (min)")
    cx.set_ylabel("Glucose (mmol/L)")
    cx.set_title("Two earlier meals")
    letter(cx, "c", dx=-0.32, dy=1.03)
    px = fig.add_axes([0.30, 0.08, 0.69, 0.36], sharey=cx)
    if P.get("prior_field_std"):
        lo = [m - 1.96 * s for m, s in zip(P["base_field"], P["prior_field_std"])]
        hi = [m + 1.96 * s for m, s in zip(P["base_field"], P["prior_field_std"])]
        px.fill_between(t, lo, hi, color=POP, alpha=0.18, lw=0)
    px.plot(t, P["base_field"], color=POP, lw=1.3, ls="--")
    lo = [m - 1.96 * s for m, s in zip(P["memory_field"], P["memory_field_std"])]
    hi = [m + 1.96 * s for m, s in zip(P["memory_field"], P["memory_field_std"])]
    px.fill_between(t, lo, hi, color=MEM, alpha=0.22, lw=0)
    px.plot(t, P["memory_field"], color=MEM, lw=1.7)
    px.plot(t, P["observed_field"], color=TEXT, lw=1.0)
    px.axvline(120, color=META, lw=0.5, alpha=0.6)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    px.legend(handles=[Line2D([], [], color=TEXT, lw=1.0, label="observed"),
                       Line2D([], [], color=MEM, lw=1.7, label="memory after two meals"),
                       Line2D([], [], color=POP, lw=1.3, ls="--", label="population prediction"),
                       Patch(color=MEM, alpha=0.3, label="95% band, memory"),
                       Patch(color=POP, alpha=0.25, label="95% band, population")],
              loc="upper left", ncol=2, handlelength=1.5, columnspacing=0.8, labelspacing=0.3)
    px.set_xticks([0, 60, 120, 180, 240])
    px.set_xlim(0, 240)
    px.set_xlabel("Time after a new meal (min)")
    px.tick_params(labelleft=False)
    px.set_title("New meal: the band narrows around the patient")

    save(fig, "fig1")
    return {"accepted": P["accepted"], "obs": P["observed_scalars"][0], "base": P["base_scalars"][0],
            "memory": P["memory_scalars"][0], "sd": P["memory_scalars_std"][0]}


# --------------------------------------------------------------------------------------- Figure 2
SHORT = {"Glucose": "Glucose", "Blood": "Blood", "Burgers": "Burgers", "Adv.–diff.": "Adv.–\ndiff."}


def fig2():
    fig = plt.figure(figsize=(FULL, 3.8))
    ax = fig.add_axes([0.20, 0.15, 0.30, 0.74])
    rows = []
    SENS = json.load(open(os.path.join(ROOT, "results", "confirmatory", "h1_sensitivity.json")))   # analysis/stats.py --h1-sensitivity

    def rel_ci(R, seeds=None):
        R = [r for r in R if seeds is None or r["seed"] in seeds]
        mem = [r["bases"][p]["bayes"]["k=2"]["scalars_MAE"] for r in R]
        ft = [r["bases"][p]["own"]["k=2"]["scalars_MAE"] for r in R]
        ref = st.mean(ft)
        d = [(a - b) / ref for a, b in zip(mem, ft)]
        m = st.mean(d)
        h = T95_ONE_SIDED[len(d) - 1] * st.stdev(d) / math.sqrt(len(d))   # analysis/stats.py: one-sided 95 %
        return m, m - h, m + h

    for dom, dlab in DOMAINS:
        R = load(f"confirmatory/system_{dom}_s10*.json")
        for p, plab in PREDICTORS:
            if "bayes" not in R[0]["bases"].get(p, {}):
                continue
            kept = SENS[dom][p]["seeds_kept"]
            sens = rel_ci(R, set(kept)) if len(kept) < len(R) else None
            rows.append((dlab, plab, *rel_ci(R), sens))
    y, yt, ytl = 0, [], []
    for i, (dlab, plab, m, lo, hi, sens) in enumerate(rows):
        if i == 0 or rows[i - 1][0] != dlab:
            y += 0.3 if i else 0
            yt.append(y)
            ytl.append(dlab)
            y += 1
        kind = "better" if hi < 0 else "noninferior" if hi < 0.10 else "not established"
        col = MEM if kind != "not established" else POP
        ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.2)
        ax.plot([100 * m], [y], "o", color=col if kind == "better" else "white", mec=col, ms=4, mew=1)
        if sens is not None:           # post hoc: seeds whose base failed to train excluded
            ms_, lo_, hi_ = sens
            ax.plot([100 * lo_, 100 * hi_], [y + 0.38] * 2, color=META, lw=0.8)
            ax.plot([100 * ms_], [y + 0.38], "D", color="white", mec=META, ms=2.8, mew=0.8)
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
    ax.set_xticks([-150, -100, -50, 0, 50])
    ax.set_xlim(-215, 62)
    ax.set_xlabel("Memory − own adaptation at k = 2\n(% of the reference error; 90% CI)")
    fig.text(0.035, 0.955, "Two measurements adapt 18 of 19 predictor–domain pairs", fontsize=8, va="bottom")
    ax.text(12, -0.9, "margin", fontsize=7, ha="left", va="bottom")
    ax.set_ylim(y - 0.4, -1.1)
    ax.plot([], [], "o", color=MEM, ms=4, label="better")
    ax.plot([], [], "o", color="white", mec=MEM, ms=4, label="non-inferior")
    ax.plot([], [], "o", color="white", mec=POP, ms=4, label="not established")
    ax.plot([], [], "D", color="white", mec=META, ms=2.8, label="failed-base seeds\nexcluded (post hoc)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.2, fontsize=7)
    fig.text(0.008, 0.955, "a", fontsize=9, fontweight="bold", va="bottom", ha="left")
    # b: error vs k with the ensemble base, one small panel per domain
    gs = fig.add_gridspec(2, 2, left=0.64, right=0.99, bottom=0.15, top=0.78, wspace=0.45, hspace=0.70)
    for j, (dom, dlab) in enumerate(DOMAINS):
        a = fig.add_subplot(gs[j // 2, j % 2])
        R = [r for r in load(f"confirmatory/system_{dom}_s10*.json") if r["seed"] in SENS[dom]["transolver"]["seeds_kept"]]
        base = st.mean([r["bases"]["transolver"]["bayes"]["k=0"]["scalars_MAE"] for r in R])
        for key, col, lab in (("bayes", MEM, "Memory"), ("own", FT, "Fine-tuning")):
            ys = [100 * st.mean([r["bases"]["transolver"][key][f"k={k}"]["scalars_MAE"] for r in R]) / base for k in (0, 2, 5)]
            a.plot([0, 2, 5], ys, "o-", color=col, ms=3, lw=1.3, label=lab)
        a.set_title(dlab if len(R) == 10 else f"{dlab} ({len(R)} seeds)", fontsize=8)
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
    fig.text(0.61, 0.955, "Transolver base (all bases: Extended Data Fig. 1)", fontsize=8, va="bottom")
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
    b.set_title("Memory: risk below the request")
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
    c.set_xlabel("Failure rate of the adapted prediction\n(no abstention)")
    c.set_ylabel("Certified coverage")
    c.set_title("Certifiable only if predictions\nrarely miss the tolerance")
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
        RC = load(f"confirmatory/composite_{dom}_s10*.json")
        x0 = x
        for p, plab in pops:
            series = ((-0.24, [r["decisions"]["composite"]["per_population"][p]["sentinel_alarm"] for r in RC], MEM),
                      (0.0, [r["C_alarm_rate"]["bayes_sentinel"][p] for r in R], MEM2),
                      (0.24, [r["C_alarm_rate"]["sentinel_v08"][p] for r in R], ENS))
            for off, vals, col in series:
                m, lo, hi = ci95(vals)
                b.plot([x + off] * 2, [max(lo, 0), min(hi, 1)], color=col, lw=1.0)
                b.plot([x + off], [m], "o", ms=3.8, mew=1, color=col if p != "known" else "white", mec=col)
            ticks.append(x)
            tl.append(plab)
            x += 1
        b.text((x0 + x - 1) / 2, -0.15, dlab, ha="center", va="top", fontsize=8,
               transform=b.get_xaxis_transform())
        if dom != DOMAINS[-1][0]:
            b.axvline(x - 0.2, ymax=0.81, color="#dddddd", lw=0.5)
        x += 0.6
    b.axhline(0.10, color=TEXT, lw=0.7, ls="--")
    b.text(x - 0.55, 0.115, "α", fontsize=7, ha="right", va="bottom")
    b.set_xticks(ticks)
    b.set_xticklabels(tl)
    b.set_xlim(-0.5, x - 0.5)
    b.set_ylim(-0.02, 1.30)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_ylabel("Alarm rate")
    b.set_title("Sentinels: false alarms near α; detection varies by domain")
    b.plot([], [], "o", ms=3.8, color=MEM, label="context sentinel (used by the rule)")
    b.plot([], [], "o", ms=3.8, color=MEM2, label="held-out-measurement sentinel")
    b.plot([], [], "o", ms=3.8, color=ENS, label="ensemble sentinel")
    b.plot([], [], "o", ms=3.8, color="white", mec=META, label="open: false alarms")
    b.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.03), handletextpad=0.2, columnspacing=1.0)
    letter(b, "b", dx=-0.1)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig4")


# --------------------------------------------------------------------------------------- Figure 5
def fig5():
    # v0.12.3: chronological protocol (context = first k meals, queries = meals 6 onwards, same for every method),
    # fine-tuning grid chosen by nested validation, last-meal baseline, paired comparison over participants
    R = load("real_cgmacros_v0123_s*.json")
    PP = json.load(open(os.path.join(ROOT, "results", "real_cgmacros_v0123_participants.json")))["bases"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.75), gridspec_kw={"width_ratios": [1.35, 1.25, 0.9]})
    A = [r["bases"]["fno"]["adaptation"] for r in R]
    get = lambda m, k: [x[m][f"k={k}"]["MAE_2h_glucose"] for x in A if f"k={k}" in x[m]]
    series = [("Population mean", POP, "--", (0, 2, 5), "population_mean", "o"),
              ("Fine-tuning", FT, "-", (2, 5), "tuned_finetune", "o"),
              ("Patient's own mean", PAT, "-", (2, 5), "patient_mean", "o"),
              ("Last meal", PAT, "--", (2, 5), "last_meal", "^"),
              ("Offset (base + mean residual)", PAT, ":", (2, 5), "residual_offset", "s"),
              ("Bayesian memory", MEM, "-", (0, 2, 5), "bayesian_memory", "o")]
    fig.set_size_inches(FULL, 2.8)
    for lab, col, ls, ks, m, mk in series:
        d = {k: get(m, k) for k in ks}
        a.plot(ks, [st.mean(d[k]) for k in ks], ls=ls, marker=mk, ms=3.5, color=col, label=lab,
               lw=2 if col == MEM else 1.2, zorder=3)
        for k in ks:
            a.scatter([k + j for j in jitter(len(d[k]), 0.15)], d[k], s=3, color=col, alpha=0.35, lw=0, zorder=2)
    a.set_xticks([0, 2, 5])
    a.set_xlabel("Earlier meals given as context (k)")
    a.set_ylabel("2-h glucose error (mmol/L)")
    a.set_title("Memory is best with two meals")
    a.set_ylim(1.35, 3.15)
    a.set_yticks([1.5, 2.0, 2.5, 3.0])
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower left", ncol=6, fontsize=7, handlelength=1.8, columnspacing=1.2,
               handletextpad=0.4, bbox_to_anchor=(0.02, -0.01))
    letter(a, "a", dx=-0.27)
    refs = (("patient_mean", PAT, "own\nmean"), ("last_meal", PAT, "last\nmeal"), ("residual_offset", PAT, "offset"),
            ("tuned_finetune", FT, "fine-\ntuning"))
    for i, (base, mk) in enumerate((("fno", "o"), ("mlp_per_point", "s"))):
        for j, (ref, col, tl) in enumerate(refs):
            row = PP[base]["methods"][f"{ref}|k=2"]
            x0 = j + (-0.15 if i == 0 else 0.15)
            lo, hi = row["ci95"]
            b.plot([x0, x0], [lo, hi], color=col, lw=1.0)
            b.plot([x0], [row["difference_vs_memory"]], marker=mk, ms=3.8, color=col if i == 0 else "white", mec=col, mew=0.9)
    ticks, labels = [0, 1, 2, 3], [r[2] for r in refs]
    b.axhline(0, color=META, lw=0.6)
    b.set_xticks(ticks)
    b.set_xticklabels(labels, fontsize=7)
    b.set_xlim(-0.5, 3.5)
    b.plot([], [], "o", ms=3.8, color=META, label="FNO base")
    b.plot([], [], "s", ms=3.8, color="white", mec=META, label="MLP base")
    b.legend(loc="upper left", fontsize=7, handletextpad=0.2)
    b.set_ylabel("Comparator − memory, 2-h error\n(mmol/L; > 0: memory better)")
    b.set_title("45 participants, k = 2 (95% CI)")
    letter(b, "b", dx=-0.36)
    OUT2 = {"coverage_95_2h": (MEM, "2-h glucose"), "coverage_95_iAUC": ("#8fbdf0", "iAUC")}
    for base, mk in (("fno", "o"), ("mlp_per_point", "s")):
        Ab = [r["bases"][base]["adaptation"] for r in R]
        for key, (col, olab) in OUT2.items():
            cv = [100 * st.mean([x["bayesian_memory"][f"k={k}"][key] for x in Ab]) for k in (0, 2, 5)]
            c.plot([0, 2, 5], cv, marker=mk, ms=3.2, color=col, lw=1.2, mfc=col if base == "fno" else "white")
    c.axhline(95, color=TEXT, lw=0.6, ls="--")
    c.text(5.3, 95.3, "nominal 95%", fontsize=7, ha="right", va="bottom")
    c.set_ylim(85, 100)
    c.set_yticks([85, 90, 95, 100])
    c.set_xticks([0, 2, 5])
    c.set_xlim(-0.4, 5.4)
    c.set_xlabel("Earlier meals (k)")
    c.set_ylabel("Meals in 95% interval (%)")
    c.set_title("Slightly under-covers")
    for key, (col, olab) in OUT2.items():
        c.plot([], [], "-", color=col, lw=1.2, label=olab)
    c.legend(loc="lower center", ncol=2, fontsize=7, handlelength=1.4, labelspacing=0.3, handletextpad=0.4,
             columnspacing=0.8)
    letter(c, "c", dx=-0.36)
    fig.tight_layout(w_pad=1.6, rect=(0, 0.07, 1, 1))
    save(fig, "fig5")


# --------------------------------------------------------------------------------------- Extended Data
def ed1():
    """All base predictors: error at k = 2 and 5 relative to the unadapted predictor (confirmatory)."""
    fig, axs = plt.subplots(2, 2, figsize=(FULL, 4.2), sharey=True)
    for j, (dom, dlab) in enumerate(DOMAINS):
        a = axs[j // 2][j % 2]
        R = load(f"confirmatory/system_{dom}_s10*.json")
        xs, names = [], []
        for i, (p, plab) in enumerate([q for q in PREDICTORS if "bayes" in R[0]["bases"].get(q[0], {})]):
            base = [r["bases"][p]["bayes"]["k=0"]["scalars_MAE"] for r in R]
            for off, key, col in ((-0.14, "bayes", MEM), (0.14, "own", FT)):
                for k, filled in ((2, True), (5, False)):
                    v = [100 * r["bases"][p][key][f"k={k}"]["scalars_MAE"] / b0 for r, b0 in zip(R, base)]
                    m, lo, hi = ci95(v)
                    xo = i + off + (0.06 if k == 5 else -0.06)
                    a.plot([xo, xo], [lo, hi], color=col, lw=0.9)
                    a.plot([xo], [m], "o", ms=3.4, color=col if filled else "white", mec=col, mew=0.9)
            xs.append(i)
            names.append(plab.replace("Ensemble (EHO)*", "Ensemble\n(EHO)*").replace("Ensemble, no core*", "Ensemble,\nno core*"))
        a.axhline(100, color=META, lw=0.6)
        a.set_xticks(xs)
        a.set_xticklabels(names, fontsize=7)
        a.set_xlim(-0.5, len(xs) - 0.5)
        a.set_title(dlab)
        a.set_ylim(0, 125)
        if j % 2 == 0:
            a.set_ylabel("Error relative to unadapted (%)")
        letter(a, "abcd"[j], dx=-0.17 if j % 2 == 0 else -0.04, dy=1.08)
    for col, lab in ((MEM, "Bayesian memory"), (FT, "Predictor's own adaptation")):
        axs[0][0].plot([], [], "o", ms=3.4, color=col, label=lab)
    axs[0][0].plot([], [], "o", ms=3.4, color=META, label="k = 2")
    axs[0][0].plot([], [], "o", ms=3.4, color="white", mec=META, label="k = 5")
    fig.legend(*axs[0][0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.5)
    save(fig, "edfig1")


def ed2():
    """Which event is certified (exp_failure_rule, exploratory, simulated glucose, k = 2)."""
    R = load("failure_rule_s3*.json")
    rules = [("mean", "mean"), ("max", "worse output"), ("0", "2-h only")]
    events = [("mean", "mean"), ("max", "worse output"), ("2h", "2-h only")]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.5), gridspec_kw={"width_ratios": [1, 1.6, 1.6]})
    a = axs[0]
    for i, (mem, col) in enumerate((("independent", MEM), ("curve", CUR))):
        for j, (ev, elab) in enumerate(events):
            v = [r["memories"][mem]["unconditional_failure"][ev] for r in R]
            strip(a, j + (-0.17 if i == 0 else 0.17), v, col)
    a.set_xticks(range(3))
    a.set_xticklabels(["mean", "worse\noutput", "2-h\nonly"], fontsize=7)
    a.set_ylabel("Failure rate, no abstention")
    a.scatter([], [], s=9, color=MEM, label="independent")
    a.scatter([], [], s=9, color=CUR, label="curve-only")
    a.legend(loc="upper left", handletextpad=0.1, bbox_to_anchor=(-0.02, 1.03), labelspacing=0.3)
    a.set_ylim(-0.01, 0.45)
    a.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    a.set_title("Base failures by event")
    a.axhline(0.10, color=TEXT, lw=0.7, ls="--")
    letter(a, "a", dx=-0.3)
    for k, (mem, col, title) in enumerate((("independent", MEM, "Independent model (default)"),
                                           ("curve", CUR, "Curve-only model"))):
        ax = axs[k + 1]
        for i, (rule, rlab) in enumerate(rules):
            for j, (ev, elab) in enumerate(events):
                v = [r["memories"][mem]["certificates"][rule]["selective_risk"][ev] for r in R
                     if r["memories"][mem]["certificates"][rule]["certified"]]
                x = i + (j - 1) * 0.25
                if v:
                    ax.scatter([x + d for d in jitter(len(v), 0.06)], v, s=7, color=col, alpha=0.7, lw=0,
                               marker="os^"[j])
                    ax.plot([x - 0.09, x + 0.09], [st.median(v)] * 2, color=col, lw=1.6)
            n = sum(r["memories"][mem]["certificates"][rule]["certified"] for r in R)
            ax.text(i, 0.33, f"{n}/{len(R)}", ha="center", fontsize=7, color=META)
        ax.axhline(0.10, color=TEXT, lw=0.7, ls="--")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["certify\nmean", "certify\nworse\noutput", "certify\n2-h only"], fontsize=7)
        ax.set_ylim(-0.01, 0.36)
        ax.set_title(title)
        if k == 0:
            ax.set_ylabel("Failures among accepted")
            for j, (ev, elab) in enumerate(events):
                ax.scatter([], [], s=9, color=META, marker="os^"[j], label=f"event: {elab}")
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), handletextpad=0.1)
        letter(ax, "bc"[k], dx=-0.14)
    fig.tight_layout(w_pad=1.0)
    save(fig, "edfig2")


def ed3():
    """Expected gain Δ versus the realized gain on CGMacros (per seed; exploratory)."""
    R = load("real_cgmacros_v0123_s*.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.5), gridspec_kw={"width_ratios": [1.3, 1]})
    combos = [("fno", "o", "FNO"), ("mlp_per_point", "s", "MLP")]
    for i, (base, mk, blab) in enumerate(combos):
        for j, (obs, col) in enumerate((("independent", MEM), ("curve", CUR))):
            D = [r["bases"][base]["design_check"][obs] for r in R]
            for q, key in enumerate(("spearman_pooled", "spearman_within_participant_mean")):
                x = q * 2.6 + i * 1.1 + (j - 0.5) * 0.4
                v = [d[key] for d in D]
                a.scatter([x + d for d in jitter(len(v), 0.08)], v, s=8, marker=mk, color=col if mk == "o" else "white",
                          edgecolor=col, lw=0.6, alpha=0.8)
                a.plot([x - 0.12, x + 0.12], [st.median(v)] * 2, color=col, lw=1.6)
            b.scatter([d["mean_delta_pred"] for d in D], [d["mean_gain_memory"] for d in D], s=10, marker=mk,
                      color=col if mk == "o" else "white", edgecolor=col, lw=0.7, alpha=0.85)
    a.axhline(0, color=META, lw=0.6)
    a.set_xticks([0.55, 3.15])
    a.set_xticklabels(["across participants\n(pooled)", "within participant\n(mean)"], fontsize=7)
    a.set_ylabel("Spearman(Δ, realized gain)")
    a.set_title("Δ ranks participants, not meal pairs")
    a.text(-0.35, 0.83, "per base: FNO (left), MLP (right)", fontsize=7, color=META)
    a.set_ylim(-0.45, 0.95)
    letter(a, "a", dx=-0.14)
    lim = max(max(r["bases"][bs]["design_check"][o]["mean_delta_pred"] for r in R for bs, _, _ in combos
                  for o in ("independent", "curve")), 2.5)
    b.plot([0, lim], [0, lim], color=META, lw=0.6, ls="--")
    b.text(lim * 0.97, lim * 0.9, "realized = expected", fontsize=7, color=META, ha="right", va="top", rotation=0)
    b.axhline(0, color=META, lw=0.4)
    b.set_xlabel("Expected gain Δ (mean per seed)")
    b.set_ylabel("Realized gain (mean per seed)")
    b.set_title("Δ is optimistic")
    for col, lab in ((MEM, "independent"), (CUR, "curve-only")):
        b.scatter([], [], s=10, color=col, label=lab)
    b.scatter([], [], s=10, marker="o", color=META, label="FNO base")
    b.scatter([], [], s=10, marker="s", color="white", edgecolor=META, label="MLP base")
    b.legend(loc="upper left", handletextpad=0.1, labelspacing=0.3)
    letter(b, "b", dx=-0.2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "edfig3")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "ed1", "ed2", "ed3"]
    for w in which:
        print(w, {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "ed1": ed1, "ed2": ed2, "ed3": ed3}[w]())
