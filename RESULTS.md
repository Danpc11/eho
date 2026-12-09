# v0.12.3: audit before submission (8 December 2026)

## CGMacros: nested fine-tuning, last-meal baseline, comparison over participants (exploratory, seeds 0-9)
Supersedes the v0.12.2 CGMacros section below for the paper. Two changes to `exp_real_cgmacros.py`:
- the fine-tuning grid (0, 10, 30 or 100 steps; learning rate 3e-4, 1e-3 or 3e-3) is chosen on a fifth of the
  training participants held out from an auxiliary base trained on the others. Before, it was chosen on
  participants the base had been trained on, from a 2x2 grid without a 0-step option;
- a last-meal baseline, and a paired comparison over the 45 participants.

Files: `results/real_cgmacros_v0123_s{0-9}.json`, from commit a38cf55 with a clean tree; pooled over
participants in `results/real_cgmacros_v0123_participants.json` (`analysis/cgmacros_participants.py`).
The per-participant errors stay in `runs/cgmacros_participants/`, which git ignores.

2-h glucose MAE (mmol/L), same 716 query meals, mean over 10 seeds:

| Method | FNO k=0 | FNO k=2 | FNO k=5 | MLP k=0 | MLP k=2 | MLP k=5 |
|---|---|---|---|---|---|---|
| Population mean | 2.02 | 2.02 | 2.02 | 2.02 | 2.02 | 2.02 |
| Base | 2.31 | 2.31 | 2.31 | 1.94 | 1.94 | 1.94 |
| Patient's own mean | | 1.92 | 1.62 | | 1.92 | 1.62 |
| Last meal | | 2.14 | 2.04 | | 2.14 | 2.04 |
| Offset | | 1.86 | 1.51 | | 1.86 | 1.52 |
| Tuned fine-tuning (nested) | | 2.35 | 2.14 | | 2.03 | 1.81 |
| Bayesian memory | 2.31 | **1.67** | **1.51** | 1.94 | **1.71** | 1.56 |
| Memory, curve-only | 2.31 | 2.20 | 1.96 | 1.94 | 1.78 | 1.71 |

- The memory at k=2 is 1.674 [1.630, 1.718] (FNO) and 1.708 [1.673, 1.744] (MLP), 95% t interval over seeds. This
  matches v0.12.2 (1.672, 1.703).
- Paired over participants (comparator minus memory, k=2, percentile bootstrap 95% CI):

  | Comparator | FNO | MLP |
  |---|---|---|
  | own mean | +0.23 [0.05, 0.41], 30/45 | +0.19 [0.03, 0.37], 28/45 |
  | last meal | +0.46 [0.28, 0.65] | +0.42 [0.25, 0.61] |
  | offset | +0.18 [0.005, 0.38], 23/45 | +0.15 [−0.02, 0.32], 21/45 |
  | fine-tuning | +0.66 [0.49, 0.85], 43/45 | +0.30 [0.19, 0.41], 37/45 |

  At k=5 the offset ties: −0.00 [−0.10, 0.08] and −0.04 [−0.11, 0.03].
- Per seed at k=2, the memory beats every comparator in 10 of 10 seeds with both bases. At k=5 it beats the offset
  in 6 of 10 seeds with FNO and 1 of 10 with MLP.
- The nested grid often picked 0 steps at k=2. Fine-tuning is still worse than the unadapted FNO base (2.35 vs
  2.31) because the choice is made on an auxiliary base.
- Coverage of the 95% interval at k=2: 2-h glucose 92.6% (FNO) and 91.9% (MLP); iAUC 92.0% and 91.6%.
- Δ check: pooled Spearman 0.35 (FNO) and 0.20 (MLP); within participant 0.02 and 0.05. Mean Δ is 2.00 against a
  realized gain of 1.14 (FNO), and 2.19 against 0.47 (MLP).
- Out of distribution: AUROC 0.48 (FNO) and 0.38 (MLP); per-seed range 0.10-0.69. Each seed has 6 held-out
  participants without T2D and 14 with T2D.
- Model-free baselines on the same queries (`exp_cgmacros_naive.py`, `results/cgmacros_naive_baselines.json`):
  own mean 1.92 and 1.62, last meal 2.14 and 2.04.

## H1 sensitivity: seeds whose base failed to train (post hoc, confirmatory files)
`python3 analysis/stats.py --dir results/confirmatory --h1-sensitivity` writes `results/confirmatory/h1_sensitivity.json`.

The rule excludes a seed for a base when its unadapted error is above twice the median unadapted error of the
ensemble base in that domain. Bases that did not train:

| Domain | Base | Seeds excluded |
|---|---|---|
| glucose | FNO | 5 |
| glucose | Transolver | 4 |
| glucose | DeepONet | 1 |
| blood | DeepONet | 2 |
| blood | ensemble | 1 |

Verdicts that change:
- glucose FNO: better → not shown (Δ +11%, UL +51%)
- glucose Transolver: better → not shown (Δ +7%, UL +44%)
- glucose DeepONet: not shown → better
- blood DeepONet: non-inferior → better

Overall, 17 of 19 pairs are non-inferior or better, and 9 of 11 against fine-tuning. In the PDEs no seed was
excluded, and the memory beats fine-tuning by 12-40%.

## Corrections to earlier statements
- **FNO with out-of-bag epoch selection, Burgers.** The text gave "certified in 4 of 10 seeds, 11 failures among
  81" for the `memory+context` decision. Fig. 3c draws the plain `memory` decision. Over seeds 0-9 and 2000-2009
  that decision was certified in 4 of 20 seeds, with 74 accepted and 7 failures (9.5%). The failure rate of the
  adapted prediction was 0.17-0.19.
- **Fig. 4b sentinel.** The composite rule uses the context sentinel, which sees only the 2 context
  measurements. Its alarm rates, from `composite_*_s10*.json` (`decisions.composite.per_population.*.sentinel_alarm`):

  | Domain | false alarms | visible shift | hidden shift |
  |---|---|---|---|
  | glucose | 0.12 | 0.96 | 0.31 |
  | blood | 0.10 | 0.98 | 0.93 |
  | Burgers | 0.11 | 0.39 | 0.58 |
  | adv.-diff. | 0.09 | 0.53 | 0.61 |

  The "Bayesian sentinel" of `twin_bayes` uses further held-out measurements and is now reported as such.
- **H2/H3.** δ = 0.10 was applied to k=2 alone, but the preregistration splits it jointly over k=2 and 5. This
  deviation is now stated in Methods.

# v0.12.2: real patients re-analysed after the code review; theory checks (7 December 2026)

## CGMacros with a chronological protocol (exploratory, seeds 0-9)
This section supersedes the v0.12.1 CGMacros section below. The earlier analysis had three problems:
- the context was k random meals, so a later meal could predict an earlier one;
- the base and fine-tuning were averaged per fold on their own splits;
- coverage mixed the two outputs.

Now the context is each held-out participant's first k meals. The queries are the same 716 later meals (the sixth
onwards) for every k and every method. Files: `results/real_cgmacros_v0122_s*.json`. Values are mean absolute error
over the two outputs, with the 2-h glucose alone in brackets (mmol/L), means of 10 seeds.

| Method | k = 0 | k = 2 | k = 5 |
|---|---|---|---|
| Population mean | 2.13 [2.02] | 2.13 [2.02] | 2.13 [2.02] |
| Patient's own mean | - | 2.09 [1.92] | 1.86 [1.62] |
| FNO base (k = 0) / offset (base + mean residual, k = 2, 5) | 2.26 [2.31] | 2.03 [1.86] | 1.73 [1.51] |
| FNO tuned fine-tuning | - | 2.47 [2.56] | 2.25 [2.24] |
| **FNO + Bayesian memory** | 2.26 [2.31] | **1.88 [1.67]** | 1.74 [1.51] |
| FNO + memory, `observation="curve"` | 2.26 [2.31] | 2.18 [2.20] | 2.02 [1.96] |
| MLP base / offset | 2.08 [1.94] | 2.03 [1.86] | 1.74 [1.52] |
| MLP tuned fine-tuning | - | 2.34 [2.26] | 2.08 [1.88] |
| **MLP + Bayesian memory** | 2.08 [1.94] | **1.89 [1.70]** | 1.76 [1.54] |
| MLP + memory, `observation="curve"` | 2.08 [1.94] | 1.95 [1.77] | 1.89 [1.69] |

- **k = 2:** the memory beats the population mean, the patient's own mean, the offset and tuned fine-tuning in
  10 of 10 seeds with both bases. The 2-h glucose error is 1.67 (95% CI 1.63-1.72) with FNO and 1.70 with MLP,
  against 1.92 for the patient's mean and 1.86 for the offset. The v0.12.1 figure was 1.64.
- **k = 5:** the offset ties the memory. Paired difference memory − offset in scalars MAE: FNO +0.015 (5/10 seeds
  better), MLP +0.025 (2/10). The meal-dependent sensitivities pay off only when context is scarce.
- **Coverage of the 95% interval:** 92-93% for 2-h glucose and 91-92% for iAUC at k = 2 and 5; 95% at k = 0.
- **Observation model "curve"** (no double counting): worse on real data. FNO becomes unstable across seeds, and
  coverage does not improve (90-92%). The preregistered model stays the main analysis.
- **Theory check (THEORY.md §2.5).** Every pair of the first 5 meals was used as a k = 2 context, 450 contexts per
  seed. Results for the independent model:

  | | FNO | MLP |
  |---|---|---|
  | Spearman(Δ, realized gain) across participants | 0.35 ± 0.25 | 0.19 ± 0.21 |
  | Spearman(Δ, realized gain) within participant | 0.02 | 0.08 |
  | Mean Δ vs realized gain (scaled squared error) | 1.99 vs 1.14 | 2.03 vs 0.47 |
  | Memory beats the offset | 64% of contexts | 62% of contexts |

  Δ indicates which patients benefit, not which meals to measure, and it is optimistic (the model is misspecified
  on real meals).
- **Out of distribution** (first two meals): AUROC 0.48 (FNO) and 0.38 (MLP); the sentinel does not detect T2D.

## Which event is certified? (exp_failure_rule, exploratory, seeds 3001-3015)
Simulated glucose, k = 2, risk 0.1, δ = 0.1, 400 test patients per seed. Certificates for three events: mean scaled
error > 1 (preregistered), worse output > 1 ("max"), 2-h glucose alone > 1 ("0"). Risk = failures among accepted,
evaluated under every event. Figure: Extended Data Fig. 2 (`paper/edfig2.pdf`).

| Memory | Unconditional failure (mean / max / 2 h) | Certified of 15 (mean / max / 2 h) | Coverage when certified (median, range) | Risk among accepted |
|---|---|---|---|---|
| independent (default) | 0.002-0.047 / 0.013-0.062 / 0.002-0.038 | 15 / 15 / 15 | mean 0.95 (0.77-1.00); max 0.95 (0.21-1.00); 2 h 0.96 (0.80-1.00) | ≤ 0.048 under any event |
| curve | 0.12-0.20 / 0.22-0.32 / 0.06-0.13 | 12 / 4 / 12 | mean 0.61 (0.35-0.71); max 0.40 (0.20-0.50); 2 h 0.77 (0.51-0.96) | 2-h cert under "max": 0.10-0.26 (12 of 12 above 0.1); mean cert under "max": 0.08-0.17 (7 of 12 above 0.1) |

- With the default memory the event barely matters: every certificate controls every event (45 of 45), usually at
  similar coverage. The "max" certificate is sometimes much more conservative (coverage 0.21 and 0.69 on seeds 3004
  and 3007).
- With the curve-only model the event matters. A certificate for the 2-h value or the mean does not control the
  worse-output event; only the "max" certificate does, and it is issued on 4 of 15 seeds.
- Own-event risk above 0.1: once in 73 issued certificates (curve "max", seed 3001: 0.14 on 400 test patients).
  The guarantee holds with probability 1 − δ over calibration sets, so this is consistent with it.
- Files: `results/failure_rule_s3001.json` to `failure_rule_s3015.json`. Seeds 3002, 3004 and 3005 ran from clean commits; the others from
  working trees whose uncommitted changes did not touch `eho/` or `experiments/exp_failure_rule.py` (3001, 3003:
  repo-review fixes later committed in db35bbd; 3006-3015: figure and paper edits).

# Exploratory v0.12.1: corrections after the confirmatory analysis (4 December 2026)

Post hoc, on new seeds (2000-2009); they do not replace the confirmatory numbers above. Files in
`results/v0.12.1/` and `results/sentinel_fields/`.

## A. exp_twin_bayes with the preregistered tolerance
The confirmatory exp_twin_bayes calibrated its certificates with the default relative tolerance. Rerun with the
preregistered absolute tolerance, risk and δ (EHO base, 10 agents, k = 2, 40 known patients per seed):

| Domain | Seeds that certify: memory / colony | Coverage (known): memory / colony | Failures among accepted (all seeds): memory / colony | Fail without abstention (memory) |
|---|---|---|---|---|
| Glucose | 10/10 / 8/10 | 0.92 / 0.26 | 1 of 369 / 4 of 107 | 0.008 |
| Blood | 10/10 / 4/10 | 0.92 / 0.22 | 0 of 369 / 4 of 87 | 0.000 |
| Burgers | 0/10 / 0/10 | 0 / 0 | - | 0.375 |
| Adv.-diff. | 0/10 / 0/10 | 0 / 0 | - | 0.340 |

Same conclusion as H2 from exp_composite_rule: the memory's certificate holds and covers most known patients in
the physiological domains; in the PDEs the EHO base fails too often for any certificate.

## B. FNO with out-of-bag epoch selection as the base predictor in the PDEs
exp_composite_rule, `EHO_PREDICTOR=fno EHO_EPOCH_SELECTION=oob`, 40 epochs, seeds 2000-2009:

| Domain | Fail without abstention (known) | Seeds that certify (composite + context) | Accepted known patients | Failures among them |
|---|---|---|---|---|
| Burgers | 0.19 | 4/10 | 81 | 11 (13.6 %) |
| Adv.-diff. | 0.29 | 1/10 | 8 | 2 |

With seeds 0-9 (v0.11.1) Burgers gave 5/10 and 7 failures in 93 accepted; pooling the 20 seeds, 18 of 174
(10.3 %). FNO + OOB lowers the base failure rate (0.35 → 0.19 in Burgers) and lets a certificate appear in some
seeds, but the observed risk sits at the requested limit and the coverage is small (~17 %). Advection-diffusion
still does not certify. **It does not lift the limit**: certification needs a base predictor whose failure rate
is close to the requested risk.

## C. Bayesian sentinel scores (by gpib-07; files in `results/sentinel_fields/`)

Post hoc, after the confirmatory analysis (seeds 1000-1009, which this does not replace). Question: the
confirmatory Bayesian sentinel missed the hidden shift of glucose (alarm rate 0.32). Diagnosis: the memory
ABSORBS that shift by adapting to the two context meals, so the residuals of the other measurements stay small.
`BayesSentinel(score=...)`: `scalars` (default, as before), `fields`, `scalars+fields`, `latent` (m'(I - Σ)^-1 m / r,
how atypical the inferred patient state is; χ²_r / r under the prior) and `all` (residual and latent tests,
each with its conformal p-value, Bonferroni). `experiments/exp_sentinel_fields.py`, protocol of part C of
exp_twin_bayes (10 agents, 300 calibration patients, α = 0.1, 40 patients per population).

Seeds 2000-2004 were used to look at the scores; `all` was redefined after them (it first averaged raw scores,
which let the residuals dominate). Seeds 2005-2009 evaluate the final version. Alarm rate at α = 0.1,
known / visible / hidden, means of 5 seeds, seeds 2005-2009:

| Domain | scalars (default) | latent | all (Bonferroni) | v0.8 sentinel |
|---|---|---|---|---|
| Glucose | 0.09 / 1.00 / 0.29 | 0.12 / 0.22 / 0.74 | 0.07 / 0.99 / **0.58** | 0.09 / 0.63 / 0.42 |
| Blood | 0.12 / 0.92 / 0.99 | 0.09 / 0.91 / 0.56 | 0.08 / 1.00 / 0.99 | 0.14 / 0.16 / 0.35 |
| Burgers | 0.09 / 0.82 / 0.49 | 0.11 / 0.45 / 0.59 | 0.06 / 0.64 / **0.88** | 0.09 / 1.00 / 0.31 |
| Adv.-diff. | 0.10 / 0.77 / 0.82 | 0.08 / 0.55 / 0.99 | 0.07 / 0.63 / **1.00** | 0.13 / 0.98 / 1.00 |

AUROC (visible / hidden vs known), seeds 2005-2009: glucose scalars 0.99 / 0.74, all 0.99 / 0.89; blood
0.97 / 0.99 and 0.99 / 0.99; Burgers 0.95 / 0.77 and 0.82 / 0.96; adv.-diff. 0.90 / 0.95 and 0.78 / 1.00.
Seeds 2000-2004 give the same picture for the single scores (latent, glucose hidden: 0.63, AUROC 0.90).

Reading:
- False alarms stay at or below the nominal 10 % with every score in every domain (0.06-0.12).
- `all` detects the hidden shift better than the default in every domain (glucose 0.29 -> 0.58, Burgers
  0.49 -> 0.88, adv.-diff. 0.82 -> 1.00, blood 0.99 -> 0.99) and keeps the visible shift in the physiological
  domains (0.99-1.00).
- The price: on the visible shift of the PDEs it drops (Burgers 0.82 -> 0.64, adv.-diff. 0.77 -> 0.63), where the
  v0.8 sentinel stays better (0.98-1.00). No single score wins everywhere.
- Not tuned further on purpose: each post hoc change would need new seeds again.

# CONFIRMATORY v0.12: the preregistered analysis in the four domains (4 December 2026)

Preregistration: `configs/preregistration.yaml` (confirmed 4 December 2026) and the glucose addendum
`configs/preregistration_glucose.yaml` (confirmed the same day; tolerances 1.23 mmol/L for the 2-h glucose and
1.00 mmol/L x h for the 0-2 h iAUC). Risk 0.10, δ = 0.10, k = 2, confirmatory seeds 1000-1009 (never used
before), every run with `EHO_DEFINITIVE=1` from a clean commit (`provenance` block in each file). 120 runs:
3 experiments x 4 domains x 10 seeds, files in `results/confirmatory/`. Means over the 10 seeds.

Which experiment measures what:
- H1: `exp_system_over_predictor` (memory vs tuned fine-tuning with the same base predictor, on an unseen regime).
- H2 and the composite rule of H3: `exp_composite_rule`, the only one that uses the **preregistered absolute
  tolerances**. (`exp_twin_bayes` calibrates its certificates with the default relative tolerance, 1.0 on the
  colony scale; its abstention numbers are therefore not the preregistered metric and are not used for H2.)
- Sentinel of H3: `exp_twin_bayes`, part C (does not depend on the tolerance).

## H1: adaptation with k = 2 (scalar error; Δ and upper limit of the paired 95 % interval, margin 10 %)
| Domain | EHO | EHO, no core | FNO | Transolver | DeepONet |
|---|---|---|---|---|---|
| Glucose | better (-0.78, -0.71) | better (-0.86, -0.69) | better (-1.67, -0.50) | better (-2.13, -0.29) | not shown (-0.46, +0.15) |
| Blood | better | better | not applicable (no regular mesh) | better | non-inferior (upper limit +0.003 < margin 0.007) |
| Burgers | better | better | better | better | better |
| Adv.-diff. | better | better | better | better | better |

"Better": non-inferior with an upper limit below 0. **H1 holds in 18 of 19 domain x predictor pairs**; the
exception (glucose with DeepONet) is better on average but its interval is too wide. Against the base predictor
without adaptation the memory is better in 19 of 19.

Correction (7 December 2026, found while writing the paper): in `exp_system_over_predictor` the reference for the
two EHO bases is the EHO's own in-context memory readout (`own_adaptation: "EHO memory"`), not tuned fine-tuning;
tuned fine-tuning is the reference only for FNO, Transolver and DeepONet. The preregistration names tuned
fine-tuning for every predictor, so the 8 EHO pairs are a deviation. Restricted to the 11 pairs with tuned
fine-tuning, H1 holds in 10 (9 better, blood with DeepONet non-inferior; glucose with DeepONet not shown).

## H2: certified abstention on known patients (exp_composite_rule, memory signal)
| Domain | Fail without abstention | Seeds that certify: memory / colony v0.9 | Coverage: memory / colony | Risk among accepted: memory / colony |
|---|---|---|---|---|
| Glucose | 0.025 | 10/10 / 7/10 | **0.84** / 0.24 | 0.011 / 0.066 |
| Blood | 0.000 | 10/10 / 3/10 | **0.93** / 0.13 | 0.000 / 0.061 |
| Burgers | 0.346 | 0/10 / 0/10 | 0 / 0 | - |
| Adv.-diff. | 0.373 | 0/10 / 0/10 | 0 / 0 | - |

**H2 holds in the two physiological domains**: the risk among accepted predictions never exceeds 0.10 and the
memory covers 3.5-7 times more patients than the colony. **In the PDE domains nothing is certified** with the
EHO base: it misses the tolerance on 35-37 % of known patients, far above the requested 10 % (the limit
anticipated in v0.11.1; with FNO + OOB Burgers certified in 5/10 exploratory seeds). Caveat: in glucose and blood
the memory almost never fails in distribution, so those certificates are not demanding.

## H3: out of distribution
Composite rule (exp_composite_rule; mixture of 48 known + 16 visible + 16 hidden patients per seed):
| Domain | Risk among accepted: certificate alone | composite rule | "+ context" signal | Coverage of the mixture (composite) | Failure AUROC on the mixture: memory / composite |
|---|---|---|---|---|---|
| Glucose | 0.147 | **0.030** | 0.043 | 0.66 | 0.60 / 0.86 |
| Blood | 0.101 | **0.011** | 0.016 | 0.54 | 0.60 / 0.80 |
| Burgers, adv.-diff. | nothing accepted | - | - | - | 0.67 / 0.67; 0.61 / 0.68 |

Sentinel, α = 0.1 (exp_twin_bayes, 40 patients per population and seed): alarm rate.
| Domain | Bayesian sentinel: known / visible / hidden | v0.8 sentinel: known / visible / hidden |
|---|---|---|
| Glucose | 0.12 / 0.99 / 0.32 | 0.10 / 0.65 / 0.34 |
| Blood | 0.10 / 0.95 / **0.99** | 0.09 / 0.16 / 0.36 |
| Burgers | 0.10 / 0.83 / 0.53 | 0.10 / 0.95 / 0.44 |
| Adv.-diff. | 0.11 / 0.76 / 0.83 | 0.10 / 0.97 / 1.00 |

**The composite rule holds** where there is something to accept: it lowers the risk among the accepted on a
shifted population from 0.10-0.15 to 0.01-0.03. **The sentinel alone is mixed**: it keeps its false alarms at the
nominal 10 % everywhere and is much better than v0.8 in blood (hidden shift 0.99 vs 0.36) and on visible
shifts in the physiological domains, but not on the hidden shift of glucose (0.32 vs 0.34) nor in the PDEs.

## Summary for the paper
H1 holds (18/19). H2 holds in glucose and blood and fails in the PDEs, where the base predictor is too
inaccurate. H3: the composite rule holds; the sentinel by itself does not beat the v0.8 one on every shift.

# Exploratory v0.12: real patients (CGMacros) and the glucose simulator (4 December 2026)

Outside the confirmatory analysis. The glucose domain (Dalla Man 2007 meal model, `eho/domains/glucose.py`)
and its preregistration addendum (`configs/preregistration_glucose.yaml`, tolerances 1.23 mmol/L for the 2-h
glucose and 1.00 mmol/L x h for the 0-2 h iAUC) were written before these runs; the addendum was confirmed afterwards, the same day, without changing the tolerance.

## Glucose simulator: composite rule pilot (seeds 100-102)
Same experiment as for the other domains (`exp_composite_rule.py`, EHO base, 10 agents, k = 2, 400 calibration
patients, risk 0.10, δ = 0.10). Files `results/composite_glucose_s10{0,1,2}.json`.

| Decision | Seeds that certify | Coverage (known) | Risk among accepted (known) | Coverage (mixture) | Risk among accepted (mixture) |
|---|---|---|---|---|---|
| Colony (v0.9) | 3/3 | 0.38 | 0.013 | - | - |
| Memory | 3/3 | 0.83 | 0.000 | 0.81 | 0.141 |
| Memory + context | 3/3 | 0.86 | 0.000 | 0.66 | 0.026 |
| Composite rule | 3/3 | 0.76 | 0.000 | 0.53 | 0.021 |

Fail without abstention: 0.00 (memory) and 0.26 (colony) on known patients, 0.14 on the mixture. AUROC of the
signal for failures on the mixture: 0.64 (memory), 0.95 (memory + context), 0.84 (composite).
Reading: the memory adapts so well to known patients that the tolerance is almost never missed; the certificate
then accepts most of them and abstention matters out of distribution, where the context surprise lowers the
risk among the accepted from 0.14 to 0.02-0.03. Caveat: with 0 failures on known patients the in-distribution
certificate is easy; the tolerance follows the preregistered rule and is not changed after seeing this.

## Real patients: CGMacros (45 participants, 941 meals), seeds 0-9 [superseded by v0.12.2 above: random context]
`experiments/exp_real_cgmacros.py`: 5-fold cross-validation by participant; a held-out participant gives k of
their meals as context and the rest are predicted. Mean absolute error over the two outputs (mmol/L and
mmol/L x h; the 2-h glucose alone in brackets), means of 10 seeds. Files `results/real_cgmacros_s*.json`.

| Method | k = 0 | k = 2 | k = 5 |
|---|---|---|---|
| Population mean | 2.14 [2.06] | 2.14 [2.06] | 2.13 [2.05] |
| Patient's own mean | - | 2.05 [1.81] | 1.85 [1.63] |
| FNO, base | 2.25 | - | - |
| FNO, tuned fine-tuning | - | 2.37 | 2.21 |
| **FNO + Bayesian memory** | 2.26 [2.33] | **1.84 [1.64]** | 1.78 [1.57] |
| MLP, base | 2.06 | - | - |
| MLP, tuned fine-tuning | - | 2.22 | 2.05 |
| **MLP + Bayesian memory** | 2.07 [1.96] | **1.82 [1.64]** | 1.76 [1.57] |

- With two meals, the memory beats the population mean, the patient's own mean and tuned fine-tuning in
  10 of 10 seeds with both bases (paired differences: -0.30, -0.22 and -0.40 to -0.53). With two meals it is as
  good as the patient's own mean with five.
- Its 95 % interval covers 92-93 % of the real meals with k = 2 (95 % with k = 0): close to nominal.
- Fine-tuning with two meals is worse than not adapting at all.
- The error is still above the tolerance (2-h glucose: 1.64 vs 1.23 mmol/L), so on real patients a certificate
  would accept few predictions; with 45 participants it cannot be calibrated anyway.
- **Out of distribution, not shown on real data**: trained on participants without diabetes or with
  prediabetes, the surprise of two meals does not tell the T2D participants apart (AUROC 0.56 with FNO, 0.48
  with MLP; range 0.11-0.85 across seeds). Their responses overlap with those of prediabetes and the fasting
  glucose is already an input. With 6 calibration participants no p-value can reach 0.1, so the alarm rate in
  these files (0) is not informative (the script now leaves it out).

# Results v0.11.1: epoch selection on out-of-bag episodes and per-output failures (3 December 2026)

Question: pilot 3 showed that FNO lets Burgers certify, that 40 epochs overfit, and that advection-diffusion does
not improve. Does choosing each agent's epoch on its out-of-bag episodes (`training.epoch_selection: oob`;
the 20 % of episodes its bootstrap left out) fix the overfitting, and which output breaks in advection-diffusion?
Same experiment (`exp_composite_rule.py`, 10 agents, k = 2, 400 calibration patients, risk 0.1, δ = 0.1,
preregistered tolerances, still unconfirmed) with **10 seeds (0-9)** per arm. Files:
`results/composite_{domain}[_fno][_oob]_s{0-9}.json`. "kn." = known patients (48 per seed), "mix." = known +
visible shift + hidden shift (48 + 16 + 16).

| Domain, predictor (epochs) | Fail without abstention (kn.) | Seeds that certify (composite + context) | Accepted kn. patients (all seeds) | Failures among accepted | AUROC memory + context (kn. / mix.) |
|---|---|---|---|---|---|
| Burgers, EHO (20) | 0.36 | 0/10 | 0 | - | 0.61 / 0.68 |
| Burgers, FNO (20) | 0.15 | 2/10 | 45 | 2 (4 %) | 0.66 / 0.83 |
| **Burgers, FNO (40, OOB)** | 0.17 | **5/10** | **93** | 7 (7.5 %) | 0.67 / **0.85** |
| Adv.-diff., EHO (20) | 0.39 | 0/10 | 0 | - | 0.60 / 0.71 |
| Adv.-diff., FNO (20) | 0.30 | 0/10 | 0 | - | 0.68 / 0.82 |
| Adv.-diff., FNO (40, OOB) | 0.28 | 0/10 (1/10 with memory or composite alone) | 0 | - | 0.71 / 0.82 |

The colony (v0.9) certifies in no seed and no arm. With the plain memory signal, Burgers FNO + OOB certifies in
2/10 seeds; the composite rule and the "+ context" signal raise it to 5/10.

Per-output failures of the memory without abstention, means of 10 seeds: P(err_j > tol_j), then the median of
err_j / tol_j in brackets. Outputs: Burgers (tol 0.17, 0.30), advection-diffusion (tol 0.044, 0.18).

| Domain, predictor | Known | Visible shift | Hidden shift |
|---|---|---|---|
| Burgers, FNO (40, OOB) | 0.13, 0.28 [0.37, 0.59] | 0.82, 0.77 [3.1, 2.0] | 0.28, 0.69 [0.58, 1.5] |
| Burgers, EHO (20) | 0.29, 0.42 [0.55, 0.84] | 0.69, 0.54 [1.7, 1.0] | 0.34, 0.65 [0.66, 1.4] |
| Adv.-diff., FNO (40, OOB) | 0.32, 0.22 [0.65, 0.51] | 0.89, 0.56 [5.1, 1.1] | 0.86, 0.58 [2.7, 1.1] |
| Adv.-diff., EHO (20) | 0.42, 0.31 [0.75, 0.69] | 0.89, 0.54 [4.7, 1.1] | 0.77, 0.44 [2.4, 0.91] |

What it says:
1. **OOB epoch selection makes the Burgers certificate usable more often**: 5 of 10 seeds certify (vs 2/10 with
   20 fixed epochs and 0/10 with the EHO), and 93 known patients are accepted in total, with 7.5 % failures among them
   (below the requested 10 %). The base failure rate does not drop (0.17 vs 0.15): what improves is the ranking
   on the mixture (AUROC 0.85) and the calibration, not the predictor's accuracy. The selected epoch varies a lot
   between agents (3 to 40, mean 22), so a fixed number of epochs was the wrong choice. Caveat: the OOB arm also
   trains for up to 40 epochs; we did not run 40 epochs without OOB with these seeds (pilot 3 with seeds 100-102:
   19 % failures, no certificate).
2. **Pilot 3 was optimistic**: with 10 seeds FNO (20) fails 15 % of the known patients (pilot: 13 %) and certifies
   in 2/10 seeds.
3. **Advection-diffusion: the first output (tol 0.044) is the one that breaks**, mostly outside the training
   distribution: its median error is 2.7-5 times the tolerance under a shift, while the second output stays
   close to its tolerance (median ratio about 1.1). On the known patients both outputs fail at similar rates
   (0.32 and 0.22 with FNO), so loosening only the first tolerance would not be enough for certifying: the base
   failure rate (0.28) is almost three times the requested risk. This is a fact for the decision on the
   preregistration (still unconfirmed), not a reason to change it after seeing the data.
4. The context surprise remains the best shift detector with every predictor (AUROC on the mixture 0.82-0.85
   with FNO).

# Pilot v0.10.4 (3): another base predictor (FNO and Transolver) in the PDE domains

Question: does abstention become certifiable in the PDE domains with a more accurate base predictor, without
loosening the tolerance (0.25 × SD)? Same experiment as pilot 2 (`exp_composite_rule.py`, seeds
100-102, 10 agents, 400 calibration patients), with `model.predictor` = fno or transolver instead of the EHO
(`EHO_PREDICTOR`). Files: `results/composite_{domain}_{predictor}_s*.json` (fno40: 40 epochs). Means of
3 seeds; "kn." = known patients (the population covered by the guarantee).

| Domain, predictor (epochs) | Fail without abstention (kn.) | Failure AUROC, memory (kn. / mixture) | AUROC, memory + context (kn. / mixture) | Certified coverage (kn.), best decision | Observed risk |
|---|---|---|---|---|---|
| Burgers, EHO (20) | 0.33 | 0.74 / 0.63 | 0.74 / 0.70 | 0 | - |
| **Burgers, FNO (20)** | **0.13** | **0.81** / 0.70 | **0.82 / 0.89** | 0.07-0.08 (composite, + context) | 0.08-0.10 |
| Burgers, FNO (40) | 0.19 | 0.64 / 0.63 | 0.63 / 0.87 | 0 | - |
| Adv.-diff., EHO (20) | 0.31 | 0.73 / 0.72 | 0.67 / 0.76 | 0.03 (+ disagreement, 1 seed) | 0.20 |
| Adv.-diff., FNO (20) | 0.36 | 0.76 / 0.73 | 0.73 / 0.84 | 0 | - |
| Adv.-diff., Transolver (20) | 0.28 | 0.66 / 0.69 | 0.64 / 0.79 | 0.10 (memory and composite; 1 seed) | 0.21-0.29 |

What it says:
1. **Burgers with FNO: first certified abstention in a PDE domain.** Failures on the known patients drop
   from a third to 13 %, the AUROC rises to 0.81-0.82 and the certificate accepts 7-8 % of the known patients with observed
   risk 0.08-0.10. Little, because the base failure rate (13 %) is still above the requested risk (10 %):
   near-perfect ranking is needed to certify much.
2. **More epochs make it worse** (FNO 40: 19 % failures, no certificate): overfitting with 40 episodes per
   regime. The number of epochs should be set by validation, not by hand.
3. **Advection-diffusion does not improve with any predictor** (28-36 % failures). The experiment does not save the
   per-output error; before confirming the preregistration we need to see which of the two tolerances (0.044 and
   0.18) is the one that breaks.
4. **Warning**: with Transolver, on seed 101 the certificate accepted 109 of 400 calibration patients (5.5 %
   failures) and on test 4 of 14 accepted failed (0.29). With p = 0.1, P(≥ 4 of 14) ≈ 0.04: compatible with
   chance (the guarantee allows failing with probability δ = 0.1), but it must be watched with more seeds.
5. The context surprise remains the best out-of-distribution detector with any predictor (AUROC
   on the mixture 0.79-0.89).

# Pilot v0.10.4 (2): "+context" signal, uncertainty inflated by the context surprise

Same experiment and pilot seeds (100-102), plus two decisions: memory+context (predictive variance
inflated by max(1, z), with z the mean leave-one-out surprise of the k context measurements: Birge
ratio, no parameters) and composite+context. New metric: AUROC of the confidence for separating the
predictions that fail from those that succeed, which measures the signal separately from LTT. Files:
`results/composite2_*.json`. Means of 3 seeds.

| Decision | AUROC Burgers (kn. / mixture) | AUROC adv.-diff. (kn. / mixture) | Blood: mixture AUROC | Blood: kn. coverage | Blood: mixture cov. / risk |
|---|---|---|---|---|---|
| memory | 0.74 / 0.63 | 0.73 / 0.72 | 0.55 | 0.99 | 0.99 / 0.07 |
| memory + disagreement | 0.74 / 0.67 | 0.73 / 0.73 | 0.64 | 0.91 | 0.82 / 0.06 |
| **memory + context** | 0.74 / 0.70 | 0.67 / 0.76 | 0.75 | **0.91** | **0.56 / 0.02** |
| composite | 0.74 / 0.68 | 0.69 / 0.76 | 0.75 | 0.87 | 0.53 / 0.01 |
| composite + context | 0.73 / 0.70 | 0.66 / 0.74 | 0.75 | 0.86 | 0.53 / 0.01 |

(In blood no known patient fails, so their AUROC does not exist.) Certificates in Burgers: none; in
advection-diffusion: only one seed with agent disagreement, coverage 0.03.

What it says:
1. **The context surprise is a good detector of out-of-distribution patients, not of errors within.** On
   the mixture it raises the AUROC (blood 0.55 → 0.75; Burgers 0.63 → 0.70) and, alone and without a gate, it achieves in
   blood almost the same as the composite rule (risk 0.02) with more coverage of the known patients (0.91 versus
   0.87). On the known patients it does not help: Burgers 0.74 → 0.74, advection-diffusion 0.73 → 0.67.
2. **Negative result for the PDE domains**: no signal goes beyond AUROC ≈ 0.75 on the known population, and with
   a third of failures that is not enough to certify risk 0.1. The in-distribution failures come from the
   error of the base predictor under certain conditions, not from the memory failing to understand the patient; a per-patient
   signal cannot rank them.
3. Consequence: in the PDE domains certifiable abstention requires a more accurate base predictor
   (FNO is far superior on a regular mesh; v0.10.2), not another signal. The memory already sits on top of FNO (v0.10.3).

# Pilot v0.10.4: composite rule and proposed tolerances (3 December 2026)

`experiments/exp_composite_rule.py`, **pilot seeds 100-102** (not the preregistration's 0-9), 10 agents,
20 epochs, k = 2. Tolerances proposed in `configs/preregistration.yaml` (0.25 × population SD, with a
measurement floor in blood), risk 0.1, δ = 0.1. Declared population: 48 known, 16 with visible shift, 16 with
hidden shift. Context sentinel with α = 0.1 and 300 patients of its own. Means of 3 seeds (indicative).
Files: `results/composite_*.json`.

**Memory failure without abstention by tolerance (multiple of the SD; known patients):**

| Domain | 0.125 SD | 0.25 SD (proposed) | 0.5 SD |
|---|---|---|---|
| Blood | 0.02 | 0.00 | 0.00 |
| Burgers | 0.67 | 0.33 | 0.04 |
| Advection-diffusion | 0.67 | 0.31 | 0.08 |

**Blood (the five decisions with a certificate; coverage / selective risk):**

| Decision | Certified | Known | Visible | Hidden | Mixture 60/20/20 | Sentinel alarm (kn./vis./hid.) |
|---|---|---|---|---|---|---|
| memory | 3/3 | 0.99 / 0.00 | 1.00 / 0.17 | 0.98 / 0.19 | 0.99 / 0.07 | — |
| memory + disagreement | 3/3 | 0.91 / 0.00 | 0.44 / 0.03 | 0.92 / 0.23 | 0.82 / 0.06 | — |
| **composite** | 3/3 | 0.87 / 0.00 | 0.00 / — | 0.04 / 0.50 | **0.53 / 0.01** | 0.12 / 1.00 / 0.96 |
| composite + disagreement | 3/3 | 0.83 / 0.00 | 0.00 / — | 0.04 / 0.50 | 0.51 / 0.01 | 0.12 / 1.00 / 0.96 |
| colony | 2/3 | 0.22 / 0.07 | 0.00 / — | 0.08 / 0.00 | — | — |

**Burgers and advection-diffusion:** with the proposed tolerance 31-33 % of the known population fails and **no
decision is certified** (a single advection-diffusion seed, with coverage 0.03). The context
sentinel alarms on 8-9 % of the known, 38-60 % of the visible and 58-60 % of the hidden patients.

What the pilot says:
1. **The composite rule does what was intended**: in blood it lowers the risk of the mixed population from 0.07
   to 0.01, rejecting 100 % of the patients with visible shift and 96 % with hidden shift, at the cost of
   lowering the coverage of the known patients from 0.99 to 0.87. The guarantee on the known population holds.
2. **In blood, abstention on the known population is still not put to the test**: the memory does not fail even at 0.125 SD.
   The difficulty of synthetic blood lies out of distribution, not within.
3. **In the PDE domains the limit is not the tolerance but the signal**: at 0.25 SD a third of the known population
   fails and the posterior uncertainty does not rank the errors well enough to certify a
   risk of 0.1 with 400 patients; at 0.5 SD there are almost no failures. Between the two there is no tolerance that
   makes the test both demanding and certifiable.

# Results v0.10.4: the Bayesian memory as a system inside Twin (3 December 2026)

Question: mounted inside `Twin` on top of the EHO colony, does the Bayesian memory predict, abstain
with a guarantee and detect shifts better than what already existed? `experiments/exp_twin_bayes.py`: 10 agents,
20 epochs, **10 seeds per domain** (the preregistration's), CPU, synthetic. Populations from
`exp_novelty.py`, 40 patients each: known (training regimes), visible shift in the
inputs and hidden shift (same inputs, different physics; in blood, the Pries law). Scalars: mean absolute
error on the colony scale; fields: RMSE divided by the RMS of the population's fields.
Abstention: LTT certificate with risk 0.1, δ = 0.1 split among 3 protocols (k = 0, 2, 5), tolerance 1
on the colony scale (the unconfirmed preregistration one), 400 calibration patients; one query
per patient. The guarantee only holds for "known". Sentinels: α = 0.1, 300 calibration patients.
Mean ± 1.96 × standard error across seeds. Files: `results/twin_bayes_*.json`.

A first campaign (3 seeds) was discarded: it calibrated the colony by coverage (without a guarantee) and the
field metric divided by each patient's standard deviation, which can be almost zero.

### Burgers (10 seeds)

| scalars, k = 2 | base | colony | memory (scalars only) | memory (scalars + fields) |
|---|---|---|---|---|
| known | 1.83 ± 0.23 | 0.87 ± 0.15 | 0.93 ± 0.11 | 0.67 ± 0.11 |
| visible | 6.15 ± 0.66 | 4.45 ± 0.54 | 2.26 ± 0.37 | 1.83 ± 0.19 |
| hidden | 2.52 ± 0.22 | 0.83 ± 0.07 | 1.23 ± 0.13 | 1.01 ± 0.13 |

| fields, k = 2 | base | colony | memory (scalars only) | memory (scalars + fields) |
|---|---|---|---|---|
| known | 0.45 ± 0.01 | 0.41 ± 0.01 | 1.32 ± 0.12 | 0.37 ± 0.01 |
| visible | 0.71 ± 0.07 | 0.50 ± 0.04 | 5.95 ± 1.29 | 0.67 ± 0.04 |
| hidden | 0.61 ± 0.01 | 0.54 ± 0.01 | 1.60 ± 0.18 | 0.50 ± 0.01 |

| abstention (k = 2) | known: coverage / risk | visible: coverage / risk | hidden: coverage / risk |
|---|---|---|---|
| memory (posterior) | 0.42 ± 0.21 / 0.09 ± 0.05 | 0.28 ± 0.22 / 0.37 ± 0.20 | 0.44 ± 0.22 / 0.28 ± 0.07 |
| memory + agent disagreement | 0.35 ± 0.20 / 0.08 ± 0.05 | 0.15 ± 0.10 / 0.28 ± 0.13 | 0.35 ± 0.21 / 0.23 ± 0.11 |
| colony | 0.05 ± 0.10 / 0.08 | 0.00 ± 0.01 / 0.78 | 0.07 ± 0.14 / 0.13 |
| failure without abstention | 0.13 ± 0.03 | 0.59 ± 0.06 | 0.39 ± 0.07 |

Certificates issued: memory 6/10, colony 1/10

*Caveat (repo review, v0.12.2):* in part B the memory rows and the colony row are not measured on the same footing.
The memory rows use one query per patient from `per_patient` and judge failure with the memory certificate's
`fail_scale`; the colony row uses `evaluate_collective`, with its own context/query split and the colony's scale and
tolerance. The coverages and risks are therefore indicative, not a paired comparison. The paper does not use this
table; the H2 comparison is `exp_composite_rule`.

| alarm rate (α = 0.1) | known | visible | hidden |
|---|---|---|---|
| Bayesian sentinel | 0.09 ± 0.04 | 0.80 ± 0.04 | 0.60 ± 0.07 |
| v0.8 sentinel | 0.10 ± 0.03 | 0.97 ± 0.03 | 0.50 ± 0.09 |

### Advection-diffusion (10 seeds)

| scalars, k = 2 | base | colony | memory (scalars only) | memory (scalars + fields) |
|---|---|---|---|---|
| known | 1.53 ± 0.15 | 0.76 ± 0.10 | 0.96 ± 0.17 | 0.71 ± 0.10 |
| visible | 11.15 ± 1.25 | 10.08 ± 1.15 | 3.06 ± 0.52 | 3.53 ± 0.70 |
| hidden | 4.54 ± 0.50 | 2.90 ± 0.41 | 1.90 ± 0.23 | 1.63 ± 0.23 |

| fields, k = 2 | base | colony | memory (scalars only) | memory (scalars + fields) |
|---|---|---|---|---|
| known | 0.68 ± 0.03 | 0.52 ± 0.02 | 1.91 ± 0.18 | 0.38 ± 0.01 |
| visible | 0.86 ± 0.05 | 0.92 ± 0.03 | 33.81 ± 5.89 | 2.62 ± 0.38 |
| hidden | 1.63 ± 0.09 | 1.78 ± 0.09 | 5.78 ± 0.61 | 1.02 ± 0.11 |

| abstention (k = 2) | known: coverage / risk | visible: coverage / risk | hidden: coverage / risk |
|---|---|---|---|
| memory (posterior) | 0.03 ± 0.06 / 0.00 | 0.00 ± 0.00 / — | 0.03 ± 0.05 / 0.55 |
| memory + agent disagreement | 0.06 ± 0.13 / 0.04 | 0.00 ± 0.00 / — | 0.08 ± 0.15 / 0.58 |
| colony | 0.00 ± 0.00 / — | 0.00 ± 0.00 / — | 0.00 ± 0.00 / — |
| failure without abstention | 0.23 ± 0.05 | 0.78 ± 0.05 | 0.64 ± 0.08 |

Certificates issued: memory 1/10, colony 0/10

| alarm rate (α = 0.1) | known | visible | hidden |
|---|---|---|---|
| Bayesian sentinel | 0.10 ± 0.03 | 0.78 ± 0.04 | 0.81 ± 0.05 |
| v0.8 sentinel | 0.11 ± 0.03 | 0.99 ± 0.01 | 1.00 ± 0.00 |

### Blood (10 seeds)

| scalars, k = 2 | base | colony | memory (scalars only) | memory (scalars + fields) |
|---|---|---|---|---|
| known | 1.00 ± 0.10 | 0.72 ± 0.09 | 0.20 ± 0.03 | 0.15 ± 0.01 |
| visible | 1.95 ± 0.28 | 1.39 ± 0.19 | 0.56 ± 0.08 | 0.63 ± 0.07 |
| hidden | 1.29 ± 0.11 | 1.06 ± 0.11 | 0.78 ± 0.10 | 0.65 ± 0.08 |

| fields, k = 2 | base | colony | memory (scalars only) | memory (scalars + fields) |
|---|---|---|---|---|
| known | 0.07 ± 0.00 | 0.07 ± 0.00 | 0.07 ± 0.01 | 0.04 ± 0.00 |
| visible | 0.15 ± 0.01 | 0.15 ± 0.01 | 0.18 ± 0.02 | 0.10 ± 0.01 |
| hidden | 0.13 ± 0.01 | 0.13 ± 0.01 | 0.22 ± 0.02 | 0.09 ± 0.01 |

| abstention (k = 2) | known: coverage / risk | visible: coverage / risk | hidden: coverage / risk |
|---|---|---|---|
| memory (posterior) | 0.97 ± 0.04 / 0.00 ± 0.00 | 0.99 ± 0.02 / 0.18 ± 0.03 | 0.95 ± 0.05 / 0.18 ± 0.04 |
| memory + agent disagreement | 0.92 ± 0.03 / 0.00 ± 0.00 | 0.24 ± 0.10 / 0.07 ± 0.07 | 0.96 ± 0.04 / 0.17 ± 0.04 |
| colony | 0.12 ± 0.09 / 0.03 ± 0.02 | 0.00 ± 0.00 / 0.00 | 0.06 ± 0.05 / 0.36 ± 0.13 |
| failure without abstention | 0.00 ± 0.00 | 0.19 ± 0.03 | 0.18 ± 0.04 |

Certificates issued: memory 10/10, colony 5/10

| alarm rate (α = 0.1) | known | visible | hidden |
|---|---|---|---|
| Bayesian sentinel | 0.09 ± 0.03 | 0.92 ± 0.05 | 0.98 ± 0.02 |
| v0.8 sentinel | 0.13 ± 0.03 | 0.24 ± 0.06 | 0.40 ± 0.12 |

## What the data say

1. **Prediction.** With 2 measurements, the memory that observes scalars and fields is the best on scalars for
   the known population in all three domains (blood 0.15 versus 0.72 for the colony; Burgers 0.67 versus 0.87;
   advection-diffusion 0.71 versus 0.76, within the noise). On fields it is the best for the known population and under
   hidden shift in all three domains. Exceptions: under hidden shift in Burgers the colony predicts
   the scalars better (0.83 versus 1.01), and under visible shift in advection-diffusion the memory's fields
   degrade (2.62 versus 0.86 for the base).
2. **To predict fields you must observe fields.** With only scalars observed, the memory predicts the
   fields WORSE than the base in every domain (e.g. 1.91 versus 0.68 in advection-diffusion). The
   field memory is the one that should be used; it is the default option from this version on.
3. **Abstention on the known population: the memory's certificate is valid and much more useful than the
   colony's.** Selective risk ≤ 0.1 in all three domains. Coverage: blood 0.97 versus 0.12; Burgers
   0.42 versus 0.05. The colony with LTT gets certified in 5 of 10 seeds in blood, 1 in Burgers and 0
   in advection-diffusion.
4. **But in blood the test is trivial**: without abstaining, 0 % of the known population fails. And in
   advection-diffusion 23 % fails: with risk 0.1 nothing gets certified. The tolerance and the risk
   are still to be decided (`configs/preregistration.yaml`, `to_decide`); until then abstention cannot be
   evaluated meaningfully.
5. **Outside the known population the certificate does not protect.** Under hidden shift the memory accepts almost everything and fails
   on 17-58 % of what it accepts. Adding the disagreement among agents helps only under visible shift (blood:
   coverage 0.99 → 0.24, risk 0.18 → 0.07). Out-of-distribution protection has to come from the sentinel.
6. **Sentinel.** Both control false alarms (≈ α). In blood the Bayesian one is far superior
   (visible shift 0.92 versus 0.24; hidden 0.98 versus 0.40). In the PDE domains the v0.8 one
   detects the visible shift better (0.97-0.99 versus 0.78-0.80) and, in advection-diffusion, the hidden one (1.00
   versus 0.81); in Burgers under hidden shift, the Bayesian one does (0.60 versus 0.50).
7. **Next methodological step:** accept a prediction only if the sentinel says "compatible" and the
   certificate accepts, and calibrate the certificate with that composite rule, so that the guarantee still holds.

Cost: about 17 min per run with 4 threads. On GPU (RTX A4000) the same run is slower: models and batches
too small to exploit it.

# Results v0.10.3: the Bayesian memory on top of any predictor (2 December 2026)

Question: does the system depend on the EHO core? On top of five base predictors (EHO, EHO without core, FNO,
Transolver, DeepONet), trained as in v0.10.2, the low-rank Bayesian memory is fitted,
now with the fields as observation and as prediction, without touching the predictor. Three seeds per
domain; CPU; synthetic; 20 patients from an unseen regime. A single model per base (no ensemble).
The errors without measurements match those of v0.10.2 (same models). Mean [95 % interval
by resampling across 3 seeds]. Files: `results/system_*.json`.

### burgers1d (3 seeds)

| Base predictor | Scalars: no measurements | own k=5 | Bayesian k=2 | Bayesian k=5 | Fields: no measurements | own k=5 | Bayesian k=5 | 95 % coverage (k=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (Hopfield core) | 0.308 [0.259, 0.380] | 0.242 [0.188, 0.315] | 0.242 [0.198, 0.304] | 0.207 [0.150, 0.269] | 0.494 [0.454, 0.562] | 0.477 [0.421, 0.569] | 0.445 [0.385, 0.561] | 0.97 |
| EHO, without core | 0.323 [0.273, 0.374] | 0.278 [0.246, 0.327] | 0.240 [0.227, 0.250] | 0.219 [0.191, 0.261] | 0.526 [0.507, 0.541] | 0.484 [0.464, 0.514] | 0.480 [0.459, 0.496] | 0.98 |
| FNO | 0.267 [0.242, 0.290] | 0.215 [0.192, 0.228] | 0.162 [0.152, 0.173] | 0.148 [0.139, 0.162] | 0.342 [0.292, 0.381] | 0.204 [0.197, 0.212] | 0.164 [0.150, 0.173] | 0.99 |
| Transolver | 0.314 [0.271, 0.387] | 0.285 [0.258, 0.319] | 0.231 [0.165, 0.281] | 0.200 [0.157, 0.244] | 0.565 [0.475, 0.723] | 0.489 [0.448, 0.571] | 0.435 [0.376, 0.531] | 0.97 |
| DeepONet | 0.368 [0.337, 0.396] | 0.318 [0.302, 0.344] | 0.235 [0.203, 0.265] | 0.198 [0.188, 0.206] | 0.460 [0.445, 0.473] | 0.443 [0.428, 0.459] | 0.364 [0.346, 0.385] | 0.95 |

Own: memory readout in the EHO; tuned fine-tuning in the others.

| Base predictor | Fail (k=2) | Failure AUROC of the standard deviation | Fail in the safest half |
| --- | --- | --- | --- |
| EHO (Hopfield core) | 0.068 | 0.67 [0.58, 0.74] | 0.040 |
| EHO, without core | 0.085 | 0.76 [0.69, 0.89] | 0.013 |
| FNO | 0.008 | 0.89 [0.69, 1.00] | 0.003 |
| Transolver | 0.070 | 0.70 [0.54, 0.84] | 0.030 |
| DeepONet | 0.070 | 0.78 [0.73, 0.83] | 0.020 |

### advdiff1d (3 seeds)

| Base predictor | Scalars: no measurements | own k=5 | Bayesian k=2 | Bayesian k=5 | Fields: no measurements | own k=5 | Bayesian k=5 | 95 % coverage (k=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (Hopfield core) | 0.127 [0.112, 0.156] | 0.110 [0.099, 0.117] | 0.106 [0.096, 0.112] | 0.100 [0.093, 0.105] | 0.656 [0.608, 0.682] | 0.647 [0.576, 0.733] | 0.528 [0.517, 0.533] | 0.93 |
| EHO, without core | 0.119 [0.101, 0.152] | 0.117 [0.100, 0.132] | 0.096 [0.093, 0.100] | 0.093 [0.089, 0.097] | 0.726 [0.686, 0.750] | 0.755 [0.695, 0.807] | 0.540 [0.523, 0.568] | 0.95 |
| FNO | 0.149 [0.121, 0.192] | 0.130 [0.118, 0.144] | 0.100 [0.087, 0.111] | 0.084 [0.076, 0.093] | 0.515 [0.487, 0.529] | 0.339 [0.332, 0.349] | 0.482 [0.437, 0.515] | 0.90 |
| Transolver | 0.124 [0.102, 0.145] | 0.121 [0.110, 0.131] | 0.085 [0.081, 0.086] | 0.078 [0.075, 0.081] | 0.613 [0.581, 0.634] | 0.571 [0.534, 0.608] | 0.522 [0.497, 0.552] | 0.94 |
| DeepONet | 0.139 [0.134, 0.145] | 0.142 [0.129, 0.152] | 0.120 [0.115, 0.129] | 0.111 [0.103, 0.119] | 0.594 [0.583, 0.602] | 0.568 [0.561, 0.576] | 0.542 [0.525, 0.551] | 0.89 |

Own: memory readout in the EHO; tuned fine-tuning in the others.

| Base predictor | Fail (k=2) | Failure AUROC of the standard deviation | Fail in the safest half |
| --- | --- | --- | --- |
| EHO (Hopfield core) | 0.038 | 0.70 [0.65, 0.75] | 0.020 |
| EHO, without core | 0.032 | 0.70 [0.47, 0.90] | 0.020 |
| FNO | 0.038 | 0.60 [0.53, 0.69] | 0.023 |
| Transolver | 0.008 | 0.95 [0.92, 1.00] | 0.000 |
| DeepONet | 0.063 | 0.67 [0.58, 0.78] | 0.033 |

### blood (cosine decay) (3 seeds)

| Base predictor | Scalars: no measurements | own k=5 | Bayesian k=2 | Bayesian k=5 | Fields: no measurements | own k=5 | Bayesian k=5 | 95 % coverage (k=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (Hopfield core) | 0.028 [0.024, 0.032] | 0.014 [0.012, 0.015] | 0.006 [0.005, 0.007] | 0.005 [0.005, 0.006] | 0.052 [0.051, 0.054] | 0.052 [0.051, 0.055] | 0.036 [0.031, 0.042] | 1.00 |
| EHO, without core | 0.027 [0.025, 0.029] | 0.010 [0.009, 0.011] | 0.007 [0.006, 0.009] | 0.006 [0.005, 0.008] | 0.078 [0.072, 0.088] | 0.078 [0.071, 0.089] | 0.053 [0.049, 0.061] | 0.99 |
| Transolver | 0.028 [0.024, 0.032] | 0.008 [0.008, 0.009] | 0.007 [0.007, 0.007] | 0.005 [0.005, 0.006] | 0.045 [0.043, 0.048] | 0.046 [0.044, 0.050] | 0.025 [0.023, 0.027] | 0.99 |
| DeepONet | 0.028 [0.024, 0.033] | 0.006 [0.006, 0.007] | 0.005 [0.004, 0.006] | 0.005 [0.004, 0.005] | 0.087 [0.085, 0.089] | 0.086 [0.085, 0.087] | 0.021 [0.020, 0.023] | 1.00 |

Own: memory readout in the EHO; tuned fine-tuning in the others.

| Base predictor | Fail (k=2) | Failure AUROC of the standard deviation | Fail in the safest half |
| --- | --- | --- | --- |
| EHO (Hopfield core) | 0.000 | no failures | 0.000 |
| EHO, without core | 0.000 | no failures | 0.000 |
| Transolver | 0.000 | no failures | 0.000 |
| DeepONet | 0.000 | no failures | 0.000 |

## Reading (3 seeds: indicative, not conclusive)

- **Scalars: the Bayesian memory improves on each predictor's own adaptation in all 14 predictor-domain
  pairs, and in all 3 seeds of each (42 of 42).** With 2 measurements it already matches or beats
  the own adaptation with 5.
- **Fields: it improves in 13 of the 14 pairs.** The exception is FNO in advection-diffusion, where fine-tuning
  is clearly better (0.34 versus 0.48, 3 of 3 seeds). In the EHO, whose memory did not adapt the
  fields, they now do drop (advection-diffusion: from 0.65 to 0.53; blood: from 0.052 to 0.036).
- **It does not depend on the core.** It works the same on top of the EHO with or without Hopfield core, FNO, Transolver and
  DeepONet. The best result in each domain is obtained on top of the best base predictor, which is not the
  EHO: FNO in Burgers (scalars 0.148, fields 0.164), Transolver on advection-diffusion scalars
  (0.078), and DeepONet and Transolver on blood fields (0.021 and 0.025).
- **Cost:** 4 to 25 milliseconds per patient, no gradient; fine-tuning takes 40 to 340.
- **Coverage of the 95 % interval:** between 0.89 and 1.00. Somewhat wide in blood and somewhat short in
  advection-diffusion on top of FNO and DeepONet.
- **Abstention: weak evidence.** With the tolerances proposed in the preregistration, between 0 %
  and 8 % of the predictions fail (in blood, none), so the AUROC is computed with very few failures. The
  predictive standard deviation ranks the failures better than chance in every measurable case (0.60 to 0.95) and the
  safest half fails less than the whole set. The certificate was not computed.
- The preregistered non-inferiority test cannot be evaluated with 3 seeds.

## Caveats

- The memory is fitted with the residuals on the predictor's own training set.
- Fine-tuning uses a small grid (10 or 30 steps; rate 0.001 or 0.003); with more steps it might improve.
- The baselines are our own compact implementations. One model per base: the ensemble version is missing.
- τ, which tempers the field likelihood, ends up between 0.08 and 0.18: the points of a field contribute
  much less information than if they were independent.

---

# Results v0.10.2: operator baselines and core ablation (2 December 2026)

Three seeds per domain; CPU; synthetic data; 25 epochs; 80 training patients from two
regimes; test on 20 patients from an unseen intermediate regime. Same data, optimizer and loss
for all. The baselines are our own compact implementations (`eho/operators.py`), not the official
codes. With k measurements, the models with memory read the context without gradient; the others are fitted
per patient (steps and rate chosen on validation). Mean [95 % interval by resampling
across 3 seeds, which with so few is almost the minimum and the maximum]. Files: `results/baselines_*.json`. EHO parameters: after compacting experts.

### burgers1d (3 seeds)

| Model | Adaptation | Parameters | Scalars k=0 | k=2 | k=5 | Fields k=0 | k=5 | Train (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (Hopfield core) | memory | 54,405 | 0.308 [0.259, 0.380] | 0.285 [0.252, 0.341] | 0.242 [0.188, 0.315] | 0.494 [0.454, 0.562] | 0.477 [0.421, 0.569] | 44 |
| EHO, attention core | memory | 105,188 | 0.326 [0.226, 0.386] | 0.270 [0.257, 0.286] | 0.237 [0.214, 0.262] | 0.548 [0.533, 0.573] | 0.518 [0.487, 0.548] | 42 |
| EHO, shared attention | memory | 67,268 | 0.304 [0.291, 0.317] | 0.267 [0.230, 0.297] | 0.242 [0.210, 0.276] | 0.514 [0.480, 0.531] | 0.515 [0.505, 0.534] | 44 |
| EHO, without core | memory | 48,308 | 0.323 [0.273, 0.374] | 0.291 [0.273, 0.319] | 0.278 [0.246, 0.327] | 0.526 [0.507, 0.541] | 0.484 [0.464, 0.514] | 42 |
| EHO, without memory | fine-tuning | 180,626 | 0.298 [0.276, 0.330] | 0.318 [0.311, 0.328] | 0.281 [0.257, 0.297] | 0.507 [0.497, 0.527] | 0.465 [0.454, 0.476] | 22 |
| Pointwise MLP | fine-tuning | 116,611 | 0.343 [0.329, 0.358] | 0.412 [0.380, 0.435] | 0.363 [0.338, 0.401] | 0.637 [0.619, 0.650] | 0.658 [0.637, 0.696] | 12 |
| FNO | fine-tuning | 62,179 | 0.267 [0.242, 0.290] | 0.239 [0.233, 0.246] | 0.215 [0.192, 0.228] | 0.342 [0.292, 0.381] | 0.204 [0.197, 0.212] | 10 |
| DeepONet | fine-tuning | 61,251 | 0.368 [0.337, 0.396] | 0.344 [0.290, 0.403] | 0.318 [0.302, 0.344] | 0.460 [0.445, 0.473] | 0.443 [0.428, 0.459] | 4 |
| Transolver | fine-tuning | 80,442 | 0.314 [0.271, 0.387] | 0.327 [0.293, 0.361] | 0.285 [0.258, 0.319] | 0.565 [0.475, 0.723] | 0.489 [0.448, 0.571] | 20 |

### advdiff1d (3 seeds)

| Model | Adaptation | Parameters | Scalars k=0 | k=2 | k=5 | Fields k=0 | k=5 | Train (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (Hopfield core) | memory | 54,725 | 0.127 [0.112, 0.156] | 0.113 [0.100, 0.124] | 0.110 [0.099, 0.117] | 0.656 [0.608, 0.682] | 0.647 [0.576, 0.733] | 31 |
| EHO, attention core | memory | 105,508 | 0.111 [0.098, 0.119] | 0.110 [0.101, 0.123] | 0.109 [0.097, 0.122] | 0.755 [0.752, 0.760] | 0.760 [0.749, 0.781] | 28 |
| EHO, shared attention | memory | 67,588 | 0.111 [0.092, 0.137] | 0.111 [0.089, 0.125] | 0.110 [0.091, 0.131] | 0.667 [0.623, 0.724] | 0.681 [0.653, 0.726] | 30 |
| EHO, without core | memory | 48,628 | 0.119 [0.101, 0.152] | 0.121 [0.101, 0.134] | 0.117 [0.100, 0.132] | 0.726 [0.686, 0.750] | 0.755 [0.695, 0.807] | 25 |
| EHO, without memory | fine-tuning | 180,626 | 0.123 [0.116, 0.132] | 0.159 [0.153, 0.162] | 0.139 [0.123, 0.148] | 0.618 [0.605, 0.634] | 0.607 [0.586, 0.629] | 14 |
| Pointwise MLP | fine-tuning | 116,611 | 0.135 [0.130, 0.142] | 0.150 [0.139, 0.158] | 0.144 [0.141, 0.146] | 0.769 [0.745, 0.788] | 0.767 [0.763, 0.774] | 8 |
| FNO | fine-tuning | 62,179 | 0.149 [0.121, 0.192] | 0.149 [0.122, 0.197] | 0.130 [0.118, 0.144] | 0.515 [0.487, 0.529] | 0.339 [0.332, 0.349] | 7 |
| DeepONet | fine-tuning | 61,251 | 0.139 [0.134, 0.145] | 0.147 [0.145, 0.151] | 0.142 [0.129, 0.152] | 0.594 [0.583, 0.602] | 0.568 [0.561, 0.576] | 3 |
| Transolver | fine-tuning | 80,442 | 0.124 [0.102, 0.145] | 0.144 [0.137, 0.148] | 0.121 [0.110, 0.131] | 0.613 [0.581, 0.634] | 0.571 [0.534, 0.608] | 14 |

### blood (cosine decay) (3 seeds)

| Model | Adaptation | Parameters | Scalars k=0 | k=2 | k=5 | Fields k=0 | k=5 | Train (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (Hopfield core) | memory | 56,297 | 0.028 [0.024, 0.032] | 0.016 [0.013, 0.017] | 0.014 [0.012, 0.015] | 0.052 [0.051, 0.054] | 0.052 [0.051, 0.055] | 40 |
| EHO, attention core | memory | 107,080 | 0.032 [0.025, 0.045] | 0.022 [0.010, 0.034] | 0.020 [0.010, 0.032] | 0.058 [0.053, 0.066] | 0.058 [0.053, 0.067] | 37 |
| EHO, shared attention | memory | 69,160 | 0.029 [0.025, 0.031] | 0.015 [0.013, 0.017] | 0.014 [0.013, 0.015] | 0.059 [0.052, 0.065] | 0.058 [0.052, 0.067] | 37 |
| EHO, without core | memory | 50,200 | 0.027 [0.025, 0.029] | 0.010 [0.010, 0.011] | 0.010 [0.009, 0.011] | 0.078 [0.072, 0.088] | 0.078 [0.071, 0.089] | 41 |
| EHO, without memory | fine-tuning | 191,978 | 0.030 [0.025, 0.034] | 0.019 [0.017, 0.020] | 0.014 [0.013, 0.014] | 0.049 [0.045, 0.052] | 0.043 [0.038, 0.048] | 29 |
| Pointwise MLP | fine-tuning | 117,252 | 0.087 [0.024, 0.209] | 0.075 [0.012, 0.201] | 0.073 [0.006, 0.204] | 0.052 [0.051, 0.054] | 0.055 [0.053, 0.057] | 17 |
| FNO | not applicable (no regular mesh) | | | | | | | |
| DeepONet | fine-tuning | 57,124 | 0.028 [0.024, 0.033] | 0.012 [0.010, 0.013] | 0.006 [0.006, 0.007] | 0.087 [0.085, 0.089] | 0.086 [0.085, 0.087] | 6 |
| Transolver | fine-tuning | 80,827 | 0.028 [0.024, 0.032] | 0.016 [0.014, 0.018] | 0.008 [0.008, 0.009] | 0.045 [0.043, 0.048] | 0.046 [0.044, 0.050] | 25 |

## Reading (3 seeds: indicative, not conclusive)

- **Fields: FNO wins by a wide margin where there is a mesh.** Relative error with k = 5: 0.20 versus 0.48
  for the EHO in Burgers and 0.34 versus 0.65 in advection-diffusion, in all 3 seeds of each domain. The
  EHO is not competitive at predicting fields on a regular mesh.
- **The EHO memory does not adapt the fields.** Its field error is the same with k = 0 as with k = 5 in all
  three domains: the memory stores and corrects scalars. Fine-tuning does use the patient's measured
  fields (FNO goes from 0.34 to 0.20 in Burgers).
- **Scalars, blood: fine-tuning of DeepONet and Transolver wins with k = 5** (0.006 and 0.008 versus
  0.014 for the EHO, 3 of 3 seeds). With k = 2 they are tied (0.012 to 0.016).
- **Scalars, advection-diffusion: the EHO beats all the fitted baselines** (0.110 versus 0.121
  to 0.144; 3 of 3 seeds versus FNO, DeepONet and MLP). In Burgers, EHO and FNO tie.
- **Ablation of the Hopfield core: there is no evidence that it adds accuracy.** On scalars, Hopfield,
  conventional attention, shared attention and no core stay within the seed-to-seed noise; in
  blood, the model WITHOUT a core is better in all 3 seeds (0.010 versus 0.014). On fields, the Hopfield
  core is better than having no core in blood and in advection-diffusion (3 of 3) and better than conventional
  attention in advection-diffusion (3 of 3), but not in Burgers. It costs the same to train.
- **What does distinguish the EHO** is adapting without gradient (a memory readout, with no copy of the model
  and no per-patient optimizer) and with fewer parameters after compacting. Accuracy does not distinguish it.
- The preregistered non-inferiority test cannot be evaluated with 3 seeds (minimum 5).

## Caveats

- Reduced-size baselines with no architecture hyperparameter search; the EHO did not have one either.
- The fine-tuning grid is small (10 or 30 steps; rate 0.001 or 0.003; all weights).
- Pointwise MLP in blood has one seed that does not converge (0.209); its mean is not representative.
- FNO does not apply to blood (point cloud without a mesh). MAML and MC dropout were not tested.

---

# Results v0.10.1: audit of v0.10.0 (2 December 2026)

Details in `docs/archive/AUDIT_v0.10.md`. One seed; CPU; synthetic data.

**A result from v0.10.0 is withdrawn.** "The stopping rule with measured gain stops at 12
simulations" (section C of v0.10, below) was produced by two defects in the reference (it always held out
the new cases and did not count them in the first round). Once corrected, the rule did not stop: it used
all 24 simulations (ensemble error on the new cases 0.621; greedy 0.644). The risk after each
refit oscillates more (0.47 to 0.64) than the gain one wants to measure.

**Preregistered tolerances (proposed, unconfirmed).** Blood: 0.8 % of the predictions fail
and the certificate is obtained by accepting everything. Burgers: 10.3 % fail and with 90 calibration patients nothing
is certified, not even with risk 0.2. Advection-diffusion: not measured.

**This file was truncated from v0.9.5 to v0.10.0** (each version only carried its own section).
It was rebuilt from the delivered zips; nothing was lost.

Results A and B of v0.10 (Bayesian memory and what to measure) do not depend on the corrected defects.

---

# Results v0.10: Bayesian memory, measurement design and measured gain (27 November 2026)

Details in `docs/archive/v0.10_BAYESIAN_MEMORY_AND_PREREGISTRATION.md`. **One seed per domain, on CPU and with
synthetic data: indicative.** 30 patients (half from an unseen intermediate regime); for each, 4
target conditions and 8 candidates to be measured. Mean absolute error on the target.

## A. Adaptation with few measurements (chosen at random)

| Domain | Method | k = 0 | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|---|
| burgers1d | No measurements (base) | 0.5099 | 0.5099 | 0.5099 | 0.5099 |
| burgers1d | EHO memory | 0.5099 | 0.3220 | 0.3020 | 0.2775 |
| burgers1d | Bayesian memory | 0.5099 | 0.2434 | 0.2373 | 0.1914 |
| burgers1d | Coverage of the 95 % interval (Bayesian) | 1.00 | 0.99 | 0.97 | 0.98 |
| blood | No measurements (base) | 0.0419 | 0.0419 | 0.0419 | 0.0419 |
| blood | EHO memory | 0.0419 | 0.0283 | 0.0255 | 0.0252 |
| blood | Bayesian memory | 0.0419 | 0.0144 | 0.0105 | 0.0073 |
| blood | Coverage of the 95 % interval (Bayesian) | 1.00 | 0.98 | 0.98 | 0.99 |

- The Bayesian memory reduces the error relative to the EHO memory in both domains and for every k.
- Its 95 % interval covers between 97 % and 99 %: the uncertainty is well calibrated, somewhat conservative.
- There is no gradient step when adapting: it is r x r linear algebra per patient.

## B. What to measure on a patient (prediction with the Bayesian memory)

| Domain | Selection criterion | 1 measurement | 2 measurements | 3 measurements |
|---|---|---|---|---|
| burgers1d | Random | 0.2625 | 0.2326 | 0.2078 |
| burgers1d | Agent disagreement | 0.2720 | 0.2107 | 0.2079 |
| burgers1d | D-optimal | 0.2014 | 0.1968 | 0.1966 |
| burgers1d | Target-oriented | 0.1996 | 0.1959 | 0.1932 |
| blood | Random | 0.0142 | 0.0093 | 0.0094 |
| blood | Agent disagreement | 0.0121 | 0.0099 | 0.0088 |
| blood | D-optimal | 0.0122 | 0.0092 | 0.0080 |
| blood | Target-oriented | 0.0113 | 0.0084 | 0.0077 |

- Choosing by information (D-optimal or target-oriented) beats random choice and agent disagreement.
  In Burgers, ONE well-chosen measurement gives the error of THREE random ones.
- Agent disagreement (the v0.8 probe) is not consistently better than random: it wins in some
  cases and loses in others, as already seen in v0.9.1.
- The difference between D-optimal and target-oriented is small here, because the target is other
  conditions of the same patient; it should grow when the target is a derived quantity (perfusion).

## C. Stopping rule with measured gain (Burgers, reserve that is exhausted in round 2)

| Stopping rule | Simulations used | Error on the new cases (agents) | Error on the new cases (ensemble) |
|---|---|---|---|
| Surprise (v0.9) | 16 of 24 | 0.678 | 0.654 |
| Measured gain (v0.10) | 12 of 24 | 0.577 | 0.537 |

- With measured gain the campaign stops at 12 simulations, just when the reserve stops bringing
  new cases; with surprise it kept going until 16. That is a 50 % saving relative to the budget of 24.
- The final error is not worse (0.577 versus 0.678), even though of those 12 simulations 3 were held out as
  reference and not used for learning. That it is LOWER is probably single-seed noise.
- "Agents" is the average of the individual errors; "ensemble", the error of the mean of the predictions.
- One seed and one domain: it must be repeated before claiming it, and with the preregistered non-inferiority test
  against the greedy strategy with the full budget (which was not run here).

## Caveats

- Comparison A does not include tuned fine-tuning or the arbiter under this same protocol: they must be
  added before claiming that the Bayesian memory is the best option.
- The Bayesian memory does not yet take part in certified abstention or in the sentinel.
- Advection-diffusion was not run in this round.

---

# Results v0.9.7: fourth external audit (27 November 2026)

Details in `docs/archive/EXTERNAL_AUDIT_v0.9.6.md`. This version fixes method and code errors; it
brings no new results except two checks.

## Abstention signal chosen using only the reference (blood, seed 1)

The signal is chosen with the reference set and frozen before looking at calibration and test:
**classifier** (AUROC 0.94 on the reference). The certificate is per observation
(one random query per patient); the other two columns are clinical readings that are NOT certified.

| Requested risk | Certified coverage | Risk per observation | Mean risk per patient | Patients with any failure |
|---|---|---|---|---|
| 0.1 | none | — | — | — |
| 0.2 | 54% | 0.11 | 0.12 | 24% |
| 0.3 | 97% | 0.26 | 0.26 | 60% |

Reading: that the risk per observation is bounded does not mean that a patient has no failure.
To claim anything per patient one must certify with that unit. One seed: indicative.

## Hopfield core energy: guaranteed descent

With the default step (α = 0.1), 0 % of steps with increasing energy (as in v0.9.6). With large
steps (α = 2 and α = 20) the fixed step violates it in ~25 % of the steps; the `armijo` mode gives 0 % in all
cases, by construction. With α = 0.1 both modes give exactly the same final energy.

## No changes to previous results

The unified inspection does not change the numbers with 2 context measurements (the check run
reproduces those of v0.9.6); it does change the behavior with 5. The results prior to v0.9.4 are still
pending regeneration.

---

# Results v0.9.6: fixing the errors that persisted (27 November 2026)

Details in `docs/archive/PENDING_v0.9.6.md`.

## Abstention signals (2 seeds per domain): AUROC for detecting failed predictions

| Confidence signal | burgers1d | advdiff1d | blood |
|---|---|---|---|
| std | 0.70 | 0.49 | 0.69 |
| mad | 0.61 | 0.48 | 0.58 |
| distance | 0.70 | 0.49 | 0.69 |
| inspection | 0.53 | 0.46 | 0.73 |
| confidence | 0.53 | 0.46 | 0.73 |
| colony | 0.63 | 0.46 | 0.66 |
| classifier | 0.69 | 0.56 | 0.76 |

Reading: **the colony's support is not the best signal in any domain.** The standard deviation among agents
beats it in Burgers and in blood, and a lightweight classifier (standard deviation, MAD and inspection) is the best or
ties in all three. In advection-diffusion no signal separates well (≈ 0.5). The colony costs about
38 ms per prediction; the others, almost nothing.

## Certifiable coverage with the corrected LTT grid

**burgers1d, seed 1** (27% failures on test). Certified coverage (true risk):

| Signal | risk 0.1 | risk 0.2 | risk 0.3 |
|---|---|---|---|
| std | none | none | 83% (0.20) |
| mad | none | none | none |
| distance | none | none | 84% (0.21) |
| inspection | none | none | none |
| confidence | none | none | none |
| colony | none | none | none |
| classifier | none | none | 79% (0.19) |

**blood, seed 1** (27% failures on test). Certified coverage (true risk):

| Signal | risk 0.1 | risk 0.2 | risk 0.3 |
|---|---|---|---|
| std | none | 65% (0.14) | 100% (0.27) |
| mad | none | none | 99% (0.27) |
| distance | none | 69% (0.15) | 99% (0.27) |
| inspection | none | 48% (0.14) | 78% (0.21) |
| confidence | none | 68% (0.18) | 68% (0.18) |
| colony | none | none | 91% (0.25) |
| classifier | none | 54% (0.11) | 97% (0.26) |

Reading:
- Up to v0.9.5 nothing was certified at any risk: the sequence of thresholds started with very few
  cases and a single failure stopped it. With the grid informed by the reference data, certification does happen,
  and **the true risk stays below the requested risk in every certified case**.
- With risk 0.1 still nothing is certified when 27 % of the predictions fail: this is a limit of
  the data and of the chosen tolerance (2 times the median error), not of the procedure.
- The colony certifies less coverage than the standard deviation among agents or the classifier at the same risk.
- One seed per domain in this table: indicative.

## Hopfield core energy with discrete steps

`EHOCentral.energy_trace()`: 480 samples per domain (Burgers, blood, advection-diffusion), 3 steps, with
the untrained and the trained model: **0 % of steps with increasing energy**. Empirical evidence; it is not
a bound.

## Safe deployment format

The deployment file is read without executing code and gives predictions identical to the original model
(difference 0.0 in scalars, fields, support and acceptance), also after compacting.

---

# Results v0.9.5: third external audit and internal audit (27 November 2026)

Details in `docs/archive/EXTERNAL_AUDIT_v0.9.4.md`: 14 of the reviewer's findings confirmed (11 fixed,
3 partially) and 4 errors of our own found and fixed.

## Is the bee dynamics needed to abstain?

`experiments/exp_abstention.py`: same agents, same prediction (the mean) and the same
Learn-then-Test certification (risk 0.1, δ = 0.1, 90 calibration patients) for seven confidence scores.
Test: 60 patients from known regimes and from an intermediate one. **One seed per domain** (the second
was cut short for time). AUROC: detecting failures (higher is better). AURC: area under the risk-coverage curve
(lower is better).

| Confidence score | burgers1d: AUROC / AURC | advdiff1d: AUROC / AURC | blood: AUROC / AURC |
|---|---|---|---|
| std | 0.67 / 0.759 | 0.57 / 0.700 | 0.60 / 0.612 |
| mad | 0.56 / 0.984 | 0.52 / 0.795 | 0.54 / 0.645 |
| distance | 0.66 / 0.763 | 0.56 / 0.704 | 0.61 / 0.612 |
| inspection | 0.48 / 1.025 | 0.47 / 0.772 | 0.77 / 0.510 |
| confidence | 0.48 / 1.027 | 0.46 / 0.787 | 0.77 / 0.509 |
| colony | 0.58 / 0.853 | 0.52 / 0.718 | 0.67 / 0.543 |
| classifier | 0.66 / 0.739 | 0.54 / 0.706 | 0.73 / 0.542 |

Certification with the same procedure:

| Score | burgers1d: certified coverage / true risk | advdiff1d: certified coverage / true risk | blood: certified coverage / true risk |
|---|---|---|---|
| std | not certified | not certified | not certified |
| mad | not certified | not certified | not certified |
| distance | not certified | not certified | not certified |
| inspection | not certified | not certified | not certified |
| confidence | not certified | not certified | not certified |
| colony | not certified | not certified | not certified |
| classifier | not certified | not certified | not certified |

(burgers1d: 34% failures, colony 37.6 ms per prediction; advdiff1d: 25% failures, colony 37.6 ms per prediction; blood: 20% failures, colony 38.5 ms per prediction.)

The conclusions from this table are in `docs/archive/EXTERNAL_AUDIT_v0.9.4.md` and must be repeated with more
seeds before changing default values.

## Clarification about the v0.9.4 comparison

The three aggregation mechanisms were calibrated for a target coverage of 80 % on validation: they do not
share a numerical threshold or exact coverage on test, and LTT was not used. That table compares the error
of the aggregation, not certified abstention.

---

# Results v0.9.4: second external audit (27 November 2026)

97 tests pass (2 only with GPU). Point-by-point details in `docs/archive/EXTERNAL_AUDIT_v0.9.3.md`.
The 21 code findings were confirmed; 18 fixed and 3 with a partial fix.

## The main finding: the calibrated colony was an average

Up to v0.9.3 the calibrated predictor always returned the arithmetic mean of the agents: the winner of
the bee dynamics never changed the predicted value. Once fixed, the three options were compared with
the same agents and the same threshold (`experiments/exp_collective_prediction.py`; scalar MAE error,
2 seeds per domain; blood with cosine decay):

| Domain (seeds) | Set | Average of agent errors | Mean | Weighted | Winner |
|---|---|---|---|---|---|
| burgers1d (2) | known | 0.3315 | 0.2974 | 0.2971 | 0.3112 |
| burgers1d (2) | intermediate | 0.2864 | 0.2451 | 0.2457 | 0.2606 |
| advdiff1d (2) | known | 0.1359 | 0.1067 | 0.1080 | 0.1199 |
| advdiff1d (2) | intermediate | 0.1365 | 0.1105 | 0.1120 | 0.1241 |
| blood (2) | known | 0.0350 | 0.0298 | 0.0285 | 0.0290 |
| blood (2) | intermediate | 0.0295 | 0.0235 | 0.0233 | 0.0232 |

- **The colony's winning center is worse than the mean**: +5.2 % error on average (worse in Burgers
  and in advection-diffusion; equal in blood).
- **The confidence-weighted mean is indistinguishable from the simple mean** (-0.5 %).
- **Averaging does help**: the mean of the predictions has 10-22 % less error than the average of the
  agents' individual errors.
- That is why `colony.prediction` defaults to `mean`; `winner` and `weighted` are options.

**Consequence for the paper:** the bee dynamics does not improve prediction. What the
colony contributes is the support used to decide whether to abstain (and, in active learning, the stopping rule).
It should be described as an "ensemble with calibrated collective abstention", not as "collective decision on the
prediction".

## Previous results that remain invalidated until regenerated

- The errors of the budget and stopping experiments (v0.7-v0.9.3) are the average of the agents'
  errors, not the error of the joint predictor. `exp_budget.py` now reports both.
- With seed 0, the candidate reserve shared seeds with training. The seeds are
  now in separate ranges and the experiment checks via fingerprints that there are no repeated episodes.
- The per-patient alarms (v0.9.2) estimated s0 with the same calibration patients, and the active
  probe did not use the same protocol when calibrating. Fixed; the figures still need to be repeated.
- Still pending from v0.9.3: repeat everything with the separate evolution set.

None of this has been rerun yet, except the comparison above.

---

# Results v0.9.3: fixes from the external audit (27 November 2026)

83 tests pass (2 only with GPU). Point-by-point detail in `docs/archive/EXTERNAL_AUDIT_v0.9.2.md`.

All 13 code findings from the audit were confirmed. 11 are fixed; 2 have a partial fix
(safe file format; end-to-end consistency between fields and scalars).

**Claims that are withdrawn or narrowed:**
- The sentinel martingale does NOT guarantee false alarms "at any time". The only guarantee is
  the per-patient alarm (marginal, under exchangeability of patients).
- The Learn-then-Test guarantee only holds with independent calibration (now mandatory) and with the
  threshold grid fixed using other data.
- The Lyapunov function of the ecology holds with frozen parameters; it does not prove stability of the
  learning system. The Hopfield energy decreases in continuous time; the discrete step has no bound.
- The foraging rule is not optimal in the active-learning sense: it uses the error before learning.

**Own finding while fixing the microvascular network:** with the fixed tolerance of 1e-10, the
hematocrit-flow coupling of the 4-level tree never converged (it stalls at ~1e-7) and the result was
returned without warning. There is now a tolerance of 1e-6, 100 iterations and a `converged` flag.

**Check that the corrected stopping rule still works** (pool exhausted in round 2,
seed 0): it stops at 16 simulations in both domains, as before. Error on the new cases: blood 0.064
(before 0.060), Burgers 0.594 (before 0.581). One seed; the differences are within the noise seen.
These runs already include recalibration after each incorporation.

Results from earlier versions have NOT been repeated with the separate evolution set or with
the new LTT grid: they must be regenerated on the cluster before citing them.

---

# Results v0.9.2: per-patient alarm and stopping rule in blood (26 November 2026)

71 tests pass (2 only with GPU). Blood with cosine decay. 3 seeds for the alarm, 2 for stopping.

## 1. Per-patient calibrated alarm

The per-sample martingale gave 0-12.5 % false alarms in blood because the samples of a patient
are not independent. Now (`Sentinel.patient_alarms`) the statistic is the patient's mean surprise
and its conformal p-value is computed against 60 calibration patients: patients are
exchangeable, so P(alarm | known patient) ≤ α.

| Seed | False alarms in 64 new known patients | Alarm under visible shift | Alarm under hidden shift | Hidden AUROC |
|---|---|---|---|---|
| 0 | 3.1 % | 25 % | 25 % | 0.66 |
| 1 | 7.8 % | 19 % | 19 % | 0.84 |
| 2 | 1.6 % | 25 % | 25 % | 0.90 |
| Mean | **4.2 % (8 of 192)**, α = 5 % | 23 % | 23 % | 0.80 |

- **The bound holds**: 4.2 % on average with α = 5 %. The guarantee is marginal (on average over
  calibration sets), which is why one seed can land at 7.8 %.
- **Power is low in blood**: with α = 5 % only 19-25 % of patients with a shift raise an alarm,
  even though the AUROC is 0.80. It separates on average, but few patients exceed the strict threshold. With 8
  samples per patient and the small discrepancy of the Pries law, it cannot do more: this is a real limit.
- In Burgers (seed 0, constant rate) power is high: false alarms 4.7 % in 64 known patients;
  alarm in 94 % of patients with a visible shift and in 75 % with a hidden shift (AUROC 0.98 and 0.91).

## 2. Stopping rule in blood (pool that runs out in round 2; ground truth = Pries law)

Scalar error on the new cases (polycythemia). Initial: 0.092 (seed 0).

| Seed | Colony: simulations / error | Greedy with 16 | Greedy with 20 | Greedy with 24 |
|---|---|---|---|---|
| 0 | 16 / 0.060 | 0.060 | 0.048 | 0.072 |
| 1 | 16 / 0.063 | 0.063 | 0.072 | 0.052 |

- **The rule stops at 16 simulations in both seeds: 33 % savings.** After the new cases
  run out it spends two more rounds (the giving-up time) and stops.
- **No measurable loss**: 0.060 and 0.063 versus 0.072 and 0.052 for greedy with 24 (mean 0.062 in
  both). Continuing to simulate known cases does not help: the greedy error goes up and down between 0.048 and
  0.072, which is retraining noise.
- Up to simulation 16 the colony and greedy choose exactly the same in blood: the colony
  contributes the decision to stop, not a better choice.
- Together with Burgers (v0.9: 16 simulations in both seeds, losses of 0.01 and 0.10), the
  defensible claim is: "the stopping rule saves a third of the simulations when the pool stops
  bringing new cases, with no loss in blood and a small loss in Burgers". 2 seeds per domain.

---

# Results v0.9.1: blood repeated with cosine decay (26 November 2026)

One CPU core. Novelty: 3 seeds with each rate. Few-shot and curves: 2 seeds. 95 % CIs
by bootstrap across seeds (with 2-3 seeds they are indicative). `EHO_RATE=cosine` in the experiments;
`training.rate: cosine` in the configuration (already enabled in `configs/blood.yaml`).

## 1. Few-shot in blood (scalar error)

| Variant | Constant rate: k = 1 / 2 / 5 | Cosine decay: k = 1 / 2 / 5 |
|---|---|---|
| No memory | 0.046 / 0.046 / 0.047 | 0.033 / 0.033 / 0.034 |
| Full memory | 0.038 / 0.036 / 0.036 | 0.024 / **0.019** / 0.017 |
| Tuned fine-tuning | 0.025 / 0.018 / 0.013 | 0.025 / 0.022 / 0.020 |
| Fast-slow arbiter | 0.020 / 0.016 / 0.012 | 0.018 / **0.015** / **0.012** |
| Triple arbiter | (not run) | **0.018** / 0.016 / 0.013 |

- **With cosine decay, memory competes again in blood**: it matches or beats fine-tuning at
  k = 2 (0.019 versus 0.022) and k = 5 (0.017 versus 0.020). The intervals overlap (2 seeds):
  it is "ties or wins", not "wins".
- With constant rate, fine-tuning won clearly (0.013 versus 0.036 at k = 5).
- **The arbiter is the most solid**: the best or tied with the best in both conditions and at all
  k, with the narrowest intervals (k = 5: [0.0117, 0.0118] with cosine).

## 2. Shifts in blood (3 seeds, mean AUROC [95 % CI])

| Detector | Visible, constant | Visible, cosine | Hidden, constant | Hidden, cosine |
|---|---|---|---|---|
| Mahalanobis on raw inputs | 1.00 | 1.00 | 0.44 | 0.44 |
| Plasmodial cosine | 0.82 [0.71, 0.89] | 0.95 [0.92, 0.99] | 0.49 | 0.45 |
| Ensemble variance | 0.74 [0.59, 0.85] | 0.96 [0.90, 1.00] | 0.48 | 0.46 |
| Site inspection | 0.75 | 0.79 | 0.68 [0.63, 0.72] | 0.68 [0.59, 0.78] |
| **Sentinel** | 0.75 [0.48, 0.95] | 0.71 [0.65, 0.77] | **0.83 [0.67, 0.97]** | **0.80 [0.66, 0.90]** |
| Sentinel, 3 random samples | 0.71 | 0.64 | 0.76 | 0.72 |
| Sentinel, 3 probed samples | 0.66 | 0.56 | 0.73 | 0.64 |

- **The hidden shift in blood (the Pries law as ground truth) is detected**: sentinel 0.80-0.83 versus
  0.68 for inspection and ~0.45 for every label-free detector. In v0.7-v0.8 it seemed undetectable; what
  changed is using the patient's full context (v0.9). The interval is wide.
- For the visible shift (polycythemia) the sentinel is not the tool: Mahalanobis on the
  inputs suffices (1.00). Cosine decay does greatly improve the model-based detectors
  (plasmodial 0.82 → 0.95; ensemble 0.74 → 0.96) and narrows the intervals.
- **Active probing makes things worse in blood** (hidden 0.64-0.73 versus 0.72-0.76 random). It helps in
  Burgers and hurts in blood: it is not general and must not be claimed as a mechanism.
- False alarms of the martingale in known patients: 0-12.5 % per run (0, 1 or 2 patients out of
  16), mean 5 %. With α = 0.05 it is at the limit: samples from the same patient are not
  independent and the guarantee is per exchangeable sequence. Calibration must be done per patient
  (one e-value per patient) before claiming the bound in blood.

## 3. Learning curves in blood with cosine (k = 2, 2 seeds)

| Episodes per regime | No memory | Full memory |
|---|---|---|
| 5 | 0.098 | 0.115 |
| 10 | 0.041 | 0.051 |
| 20 | 0.055 | 0.036 |
| 40 | 0.033 | **0.019** |

Same conclusion as with constant rate: memory helps from about 20 episodes per regime and
gets in the way with 5-10. The no-memory curve is still not monotonic (0.041 with 10, 0.055 with 20): with 2
seeds it cannot be distinguished from noise.

## What remains of the paper's claims, in blood

1. Few-shot: defensible as "memory matches fine-tuning without gradient steps, and the
   arbiter beats both", with cosine decay. Not as "memory wins".
2. Novelty: the hidden shift is detected with the sentinel (0.80-0.83); the visible one, with the inputs.
3. Fewer simulations: not demonstrated in blood (the stopping rule was only tested in Burgers).
4. Abstention: the false-alarm bound is at the limit in blood; per-patient calibration is missing.

---

# Results v0.9: efficiency audit and reformulations (26 November 2026)

70 tests pass (2 only with GPU). Everything on ONE CPU core. Seeds: 3 for novelty (Burgers and
advection-diffusion) and stability; 2 for learning curves and stopping; 1 for blood and the triple arbiter.

## 1. Where the cost was going

| Finding | Change | Measured effect |
|---|---|---|
| 92 % of the parameters were in 12 experts; the ecology keeps 2 alive | `EHOCentral.compact()` | 193 thousand → 54 thousand parameters (−72 %); identical predictions |
| The sentinel did one pass per sample and per agent | Masked LOO in one pass per agent (`k=None`) | A passes instead of A·B; it also detects better (table 2) |
| `consolidate` recomputed the batch state | reuses the one from the forward pass | one fewer pass through the Hopfield core per batch (not measured separately) |
| The colony integrated 1,500 steps for each sample in abstention | cutoff when support stops changing and the sum of supports does not reach the quorum | ties between good options are not cut off (test) |

Current cost: 20 epochs with 80 episodes take 9-18 s; inference, 0.16-0.24 ms per sample.

## 2. Sentinel with the patient's full context (3 seeds, mean AUROC [95 % CI])

| Detector | Burgers visible | Burgers hidden | Adv.-diff. visible | Adv.-diff. hidden |
|---|---|---|---|---|
| Site inspection (v0.7) | 0.88 [0.87, 0.90] | 0.74 [0.68, 0.85] | 0.91 | 0.89 [0.86, 0.94] |
| Sentinel v0.8 (context of 2) | 0.99 | 0.77 [0.72, 0.84] | 0.96 | 1.00 |
| **Sentinel v0.9 (full context)** | 0.96 [0.92, 0.99] | **0.93 [0.91, 0.96]** | 0.97 | **1.00** |
| 3 random samples | 0.83 [0.66, 0.93] | 0.75 [0.70, 0.80] | 0.95 | 0.96 |
| **3 samples by active probing** | **0.93 [0.90, 0.96]** | **0.82 [0.79, 0.85]** | 0.97 | 0.98 |

- The hidden shift in Burgers goes from 0.77 to 0.93 when using the remaining 7 samples as context.
- **Active probing now does hold up with 3 seeds** in Burgers (hidden 0.82 versus 0.75;
  visible 0.93 versus 0.83, with intervals that barely touch). In v0.8.1, with context of 2, it did not.
- Martingale (α = 0.05): 0 false alarms in known patients across the 6 runs. Alarm under the hidden shift:
  75-100 % in advection-diffusion, 0-31 % in Burgers (8 samples per patient give little evidence).
- **Blood (1 seed) is still the weak point**: sentinel 0.48 visible and 0.67 hidden; inspection
  0.78 and 0.63. Blood results change a lot from one run to another (see point 5).

## 3. Reformulated stopping rule (Burgers, pool that runs out in round 2)

Before, the gain of a simulation was max(s − 1, 0): half of the known cases counted as
learning. Now it is max(s / s_ref − 1, 0), with s_ref = 90th percentile of the error on known cases.

| Seed | Colony v0.9: simulations / error | Greedy with 16 | Greedy with 24 |
|---|---|---|---|
| 0 | 16 / 0.581 | 0.564 | 0.571 |
| 1 | 16 / 0.657 | 0.611 | 0.561 |

It stops at 16 in both seeds (33 % savings; in v0.8 it stopped in one of two). It loses 0.01 and 0.10
versus greedy with 24. Note: these runs used `useful_threshold = 0`; the default value was set
to 0.1 so that the rule also stops when the reference is not calibrated.

## 4. Arbiter among three predictors (episodic memory, full memory and fine-tuning; 1 seed)

| Domain | Variant | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|
| Adv.-diff. | Best single predictor (episodic memory) | 0.113 | 0.107 | 0.101 |
| | Fast-slow arbiter (v0.8) | 0.115 | 0.112 | 0.109 |
| | **Triple arbiter** | **0.102** | **0.100** | **0.098** |
| Burgers | Fast-slow / triple arbiter, k = 5 | | | 0.249 / 0.248 |

## 5. Training stability (no memory, 3 seeds, scalar error)

| Domain | Ecology | Constant rate (per seed) | Cosine decay (per seed) |
|---|---|---|---|
| Blood | yes | 0.056, 0.036, 0.102 | **0.035, 0.030, 0.034** |
| Blood | no | 0.059, 0.045, 0.049 | 0.039, 0.030, 0.034 |
| Burgers | yes | 0.335, 0.359, 0.349 | 0.349, 0.301, 0.319 |
| Burgers | no | 0.353, 0.337, 0.329 | 0.353, 0.319, 0.340 |

In blood cosine decay halves the error and almost eliminates the variation between seeds.
In Burgers the scalars change little and the fields get worse (0.50 → 0.55 with ecology). It remains an
option (`fit_central(schedule="cosine")`), not the default. `experiments/exp_stability.py`.

## 6. Learning curves: does memory save simulations? (k = 2, 2 seeds)

| Episodes per regime | Blood: without / with memory | Burgers: without / with memory |
|---|---|---|
| 5 | 0.093 / 0.066 | 0.349 / 0.387 |
| 10 | 0.050 / 0.053 | 0.388 / 0.370 |
| 20 | 0.036 / 0.032 | 0.334 / 0.329 |
| 40 | 0.046 / 0.020 | 0.349 / 0.267 |

**Memory does not reduce the simulations needed when there are very few.** Its advantage grows with
data: it needs 20-40 episodes per regime to learn to read. What the data support is that
it makes better use of simulations, not that fewer are needed. The no-memory curve in blood is not
monotonic (0.036 with 20, 0.046 with 40) because of the instability in point 5.

## 7. Ruled out

- Rebuilding the plasmodial memory at the end did NOT cause the suspected regression: with and without
  rebuilding, 0.0201 / 0.0202 in blood, 0.267 / 0.261 in Burgers, 0.129 / 0.123 in adv.-diff. (k = 2).

## Pending

- Repeat blood with cosine decay in all experiments (novelty, few-shot, curves).
- Triple arbiter and learning curves with more seeds; stopping rule with `useful_threshold = 0.1`.
- 10 seeds on the cluster. Not implemented: uninformed agents, context gating, MC dropout, MAML.

---

# Results v0.8.1: what could be resolved without the cluster (25 November 2026)

All on CPU. **Three seeds where indicated, one elsewhere.** 95 % CIs by bootstrap across seeds
(with 3 seeds they are wide and indicative). The tables are regenerated with `python3 analysis/stats.py`.

## 1. Hidden and visible shift: sentinel (3 seeds in Burgers and advection-diffusion)

| Detector | Burgers visible | Burgers hidden | Adv.-diff. visible | Adv.-diff. hidden |
|---|---|---|---|---|
| Mahalanobis on the key (best label-free) | 0.81 [0.77, 0.87] | 0.47 | 0.99 | 0.51 |
| Plasmodial resistance | 0.78 [0.66, 0.89] | 0.46 | 0.99 | 0.50 |
| Ensemble variance | 0.79 [0.76, 0.82] | 0.51 | 0.48 | 0.51 |
| Site inspection (v0.7) | 0.89 [0.89, 0.90] | 0.69 [0.58, 0.81] | 0.91 | 0.92 [0.89, 0.94] |
| **Sentinel: normalized surprise** | **0.99 [0.98, 1.00]** | **0.77 [0.72, 0.84]** | 0.96 [0.91, 0.99] | **1.00** |
| Sentinel: martingale | 0.99 | 0.77 [0.73, 0.82] | 0.96 | 1.00 |
| Sentinel, 3 random samples | 0.92 | 0.61 [0.56, 0.66] | 0.93 | 0.98 |
| Sentinel, 3 samples by active probing | 0.92 | 0.63 [0.57, 0.72] | 0.95 | 0.99 |

- **The sentinel holds up with 3 seeds**: it beats inspection on the hidden shift (0.77 versus 0.69
  in Burgers; 1.00 versus 0.92 in advection-diffusion) and on the visible one in Burgers (0.99 versus 0.89).
- **Active probing does not hold up**: the advantage in seed 0 (0.72 versus 0.60) was noise; with 3
  seeds it ends up at 0.63 versus 0.61. It must not be claimed in the paper as it stands.
- With 3 seeds, the label-free detectors are weaker in Burgers than they seemed with one
  (kNN on the key 0.68 [0.51, 0.86]); none goes above 0.5 on the hidden shift, as theory predicts.
- CA1-type detector (Hopfield energy over the nodes): visible 0.66-0.68 in Burgers, 0.99 in
  advection-diffusion, 0.75 in blood. It does not improve on the others: it is left as an option (`novelty: energia`).
- Martingale (α = 0.05, 8 samples per patient): false alarms in known patients 0 %, 0 %, 0 %, 0 %, 6 %
  and 6 % (one of 16) across the six runs; hidden shift 94-100 % in advection-diffusion and 0 % in Burgers
  (8 samples do not accumulate enough evidence even though the AUROC is 0.77).
- **Blood (1 seed): the sentinel helps little** (visible 0.80, hidden 0.60; inspection gave 0.57 and
  0.52). On the visible shift Mahalanobis on the inputs wins (0.99). The Pries law as a hidden
  shift remains almost undetectable: the colony predicts it almost as well as the known cases.

## 2. Few-shot: fast-slow arbiter (scalar error MAE)

| Domain | Variant | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|
| Burgers (3 seeds) | Full memory | 0.296 | **0.254** | 0.237 |
| | Tuned fine-tuning | 0.375 | 0.361 | 0.298 |
| | Arbiter | **0.284** | 0.263 | **0.225** |
| Adv.-diff. (1 seed) | Episodic memory | **0.113** | **0.107** | **0.101** |
| | Full memory | 0.172 | 0.181 | 0.184 |
| | Tuned fine-tuning | 0.175 | 0.150 | 0.134 |
| | Arbiter (full + fine-tuning) | 0.132 | 0.128 | 0.118 |
| Blood (1 seed) | Full memory | 0.058 | 0.056 | 0.055 |
| | Tuned fine-tuning | **0.024** | **0.018** | **0.011** |
| | Arbiter | 0.024 | 0.018 | 0.011 |

- The arbiter is never far from the better of its two components and sometimes beats them (Burgers k = 1 and 5).
  It does its job: there is no need to choose by hand between memory and fine-tuning.
- **In blood, with this configuration (40 episodes per regime, 20 epochs), memory adapts nothing**
  (0.058 → 0.055) and tuned fine-tuning wins by a lot. With the original configuration (60 episodes,
  30 epochs, `exp_central_fewshot.py`) memory does adapt: 0.057 without context → 0.0149 with k = 2 →
  0.0145 with k = 5, versus 0.0151 and ~0.010 for fine-tuning. That is, in blood memory ties with
  fine-tuning at k = 2 and loses at k = 5, and its advantage depends on how much it was trained.
  **Claim 1 does not hold in blood as written.**
- Warning: in that run, full memory without context got worse compared with v0.6 (0.026 → 0.057) and with
  context ended up somewhat worse (0.0115 → 0.0149). It may be an effect of rebuilding the plasmodial memory at the
  end of training (v0.7) or noise from a single seed; it must be measured with `rebuild=False`.
- In advection-diffusion, episodic memory alone is the best and full memory makes it worse: the arbiter
  should also arbitrate between memories.

## 3. Stopping rule with a pool that runs out (Burgers; new cases only in rounds 0 and 1)

| Seed | Greedy: simulations / error | Colony v0.8: simulations / error | Savings | Loss |
|---|---|---|---|---|
| 0 | 24 / 0.571 | 16 / 0.619 | 33 % | +0.047 |
| 1 | 24 / 0.561 | 24 / 0.606 | 0 % | +0.046 |

The rule stopped in one seed of two. In the other it kept spending even though there were no more new cases: the
known ones still left gain above the threshold. The savings exist but are not reliable yet;
`useful_threshold` and `giving_up` need to be tuned with more seeds. The colony stays ~0.05 above
greedy in error in both.

## 4. Ecology in continual learning (blood: healthy → prediabetes → T2D; 3 seeds)

| Variant | Mean final error | Forgetting on healthy | Species |
|---|---|---|---|
| No ecology | 0.177 [0.111, 0.306] | -0.122 | 4 |
| Ecology (Lotka-Volterra) | **0.119 [0.114, 0.123]** | -0.312 | 2 |
| Ecology with succession | 0.118 [0.115, 0.122] | -0.300 | 2 |

- **Ecology does help in continual learning**: lower error and, above all, much less variation
  between seeds (without ecology one seed went to 0.306). This confirms what theory predicts: it is useful
  when the environment changes, not in static tasks.
- **Succession changes nothing** here (0.118 versus 0.119).
- **Chesson diagnostic: 0 of 1 pairs satisfies the coexistence inequality** in all stages and
  seeds; 2 species remain with high niche overlap (0.62-0.99). The two species that
  survive do not coexist stably according to the criterion: they are kept by the abundance floor,
  not by niche partitioning. The benefit comes from selection (extinguishing bad experts), not from
  diversity. It must be described that way.

## 5. Bugs fixed

- `load_state_dict` failed in fine-tuning with variable-size memories (`exp_central_fewshot.py`
  had been broken since v0.4): now `train_central.load_flexible`.

## Pending

- 10 seeds on the cluster; blood with more than one seed in everything.
- Measure the effect of rebuilding the memory (`rebuild`) on reading in blood.
- Not implemented: uninformed agents (Couzin 2011), context gating (Masse 2018), MC dropout, MAML.

---

# Results v0.8: biological mechanisms with a mathematical model (26 November 2026)

66 tests pass (2 only with GPU). **One seed, on CPU: indicative.** The paper's figures come
from `experiments/grid.py` with 10 seeds.

## What was implemented

| Mechanism | Organism and reference | File | Property tested |
|---|---|---|---|
| Stopping by marginal value + giving-up time | Foraging; Charnov 1976, McNamara 1982 | `foraging.py`, `twin.propose` | Maximizes gain per simulation; never stops cold |
| Separating commitment (quorum) from stopping | *Temnothorax*; Pratt and Sumpter 2006 | `twin.propose` (`active.stopping: mvt`, default) | If the colony gets stuck, it commits to the one with the highest value |
| Increasing cross-inhibition σ(t) and minimum discovery γ_min | Bees; Seeley et al. 2012, Pais et al. 2013 | `colony.py` (`urgency_sigma`, `gamma_min`) | No deadlock or perpetual abstention |
| ACh/NE normalized surprise | Yu and Dayan 2005 | `sentinel.py` | Error relative to the expected uncertainty |
| Conformal test martingale | Vovk et al. 2003, 2021 | `sentinel.py` | False alarm ≤ α at any time (Ville) |
| Adaptation by integral feedback | *E. coli* chemotaxis | `Sentinel.adaptive` | Responds to changes, not to the baseline level |
| Active probing | Electric fish, bats | `sentinel.choose_probe` | Which k samples to measure, without labels |
| Fast-slow arbiter by inverse precision | Complementary systems; Daw et al. 2005 | `mixture.py` | Minimum variance: lower envelope of memory and fine-tuning |
| Succession (pioneer epochs without Lotka-Volterra) | Ecological succession | `train_central.py` (`model.succession`) | No selection while fitnesses are noise |
| Chesson coexistence diagnostic | Chesson 2000 | `ecology.chesson_diagnostic` | ρ < κ_i/κ_j < 1/ρ: explains when ecology can help |

Bug fixed: the fine-tuning in `baselines.py` (v0.7) loaded the state into a new model and failed
with variable-size memories; now the whole model is copied.

## Stopping (Burgers, budget of 4 per round, 4 rounds)

| Strategy | Simulations | Scalar error on the new cases | Fields on the new cases |
|---|---|---|---|
| Initial | 0 | 1.436 | 6.09 |
| Greedy value | 16 | **0.546** | 2.47 |
| Colony v0.7 (quorum decides to stop) | 4 | 0.972 | 3.37 |
| Colony v0.8 (foraging + urgency) | 16 | 0.647 (0.565 with 12) | **2.29** |

v0.8 no longer stops too early: it picks 4 of 4 new cases in each round and goes down from 0.972 to
0.647. Here the rule did not stop, and that was correct: each round brought 6 new candidates that kept
teaching (marginal gain above the mean rate). It ends 0.10 above greedy at the
end, although in round 3 it was below (0.565 versus 0.589): with one seed this is noise. A
scenario where stopping is the right thing (a pool of new cases that runs out) is still missing to measure the savings.

## Hidden and visible shift (AUROC, seed 0)

| Detector | Burgers visible | Burgers hidden | Adv.-diff. visible | Adv.-diff. hidden |
|---|---|---|---|---|
| Best label-free (v0.7) | 0.89 | 0.49 | 1.00 | 0.54 |
| Site inspection (v0.7) | 0.89 | 0.68 | 0.92 | 0.89 |
| **Sentinel: normalized surprise** | **0.98** | **0.76** | 0.98 | **1.00** |
| Sentinel: conformal martingale | 0.98 | 0.73 | 0.98 | 1.00 |
| Sentinel with 3 random samples | 0.96 | 0.60 | 0.97 | 0.99 |
| Sentinel with 3 samples by active probing | 0.93 | **0.72** | 0.92 | 1.00 |

Martingale alarm rate (α = 0.05; 8 samples per patient): known 0 % in both domains
(false-alarm control); hidden 100 % in advection-diffusion and 0 % in Burgers (the evidence from 8
samples is not enough to cross 1/α = 20); visible 56-75 %.

**Reading.** Normalizing the error by the expected uncertainty is what helps most: it raises the hidden
shift from 0.68 to 0.76 in Burgers and from 0.89 to 1.00 in advection-diffusion. With only 3 samples per
patient, choosing them by disagreement among agents raises the hidden shift from 0.60 to 0.72 in Burgers; for
the visible shift probing does not help (0.93 versus 0.96).

## Few-shot (Burgers, intermediate regime, scalar error MAE / fields relative L2)

| Variant | k = 1 | k = 2 | k = 5 |
|---|---|---|---|
| No memory | 0.334 / 0.50 | 0.334 / 0.49 | 0.344 / 0.49 |
| Full memory | 0.335 / 0.59 | 0.290 / 0.60 | 0.268 / 0.60 |
| Tuned fine-tuning | 0.365 / 0.59 | 0.317 / 0.56 | 0.287 / 0.49 |
| **Fast-slow arbiter** | **0.326 / 0.48** | **0.274 / 0.47** | **0.249 / 0.46** |

The arbiter stays below both curves at all k, in scalars and in fields (the minimum-variance
property). In Burgers full memory already beats fine-tuning also at k = 5 (0.268
versus 0.287), but makes the fields worse; the arbiter keeps the best of each. Fine-tuning
costs 0.06-0.07 s per patient and memory 0.006 s.

## Pending

- 10 seeds (`experiments/grid.py`) and the pool-runs-out scenario for the stopping rule.
- Measure the Chesson diagnostic and succession in continual learning (healthy → prediabetes → T2D).
- CA1 discrepancy (Hopfield energy) as a detector, uninformed agents (Couzin 2011) and context
  gating (Masse 2018): recommended in the review, not implemented.

---

# Results v0.7: audit for Nature Computational Science (26 November 2026)

60 tests pass (2 only run with GPU). **A single seed per experiment, on CPU: they are
indicative.** The figures for the paper come from `experiments/grid.py` with 10 seeds.

## Changes

1. **Plasmodial memory: two bugs fixed.** (a) Nodes were stored with the episode key and
   the novelty of a candidate was queried without context: two different spaces. Now each node also stores
   its context-free position. (b) Nodes written during training stayed in the space
   of old encoders. Now the network is rebuilt with the final encoder (`rebuild_memory`).
2. **Novelty by Kirchhoff effective resistance** (`model.novelty: resistance`). A first attempt with
   low ground conductance (0.1) did not separate the far from the near: the resistance to ground masked the
   distance. With 10 it does separate, and a node used in a sustained way has less resistance than one rarely used.
   The closed formula matches the direct solution of the augmented Laplacian (test).
3. **Abstention with Learn-then-Test guarantee** (`colony.calibration: ltt`), one query per patient.
   The threshold sequence starts at the minimum number of cases that can give significance
   (22 with risk 0.1 and δ = 0.1); if it started at 1 it would always stop at the first step.
4. Baselines, Burgers with a real solver, Pries law as hidden ground truth, PDEBench, domain from
   file, The Well, grid and statistics: see README.

## Novelty: AUROC against known cases (`exp_novelty.py`, seed 0)

Visible shift: high frequency (advection-diffusion, Burgers) or polycythemia (blood).
Hidden shift: extreme regime of hidden parameters; in blood, the Pries law as ground truth.

| Detector | Adv.-diff. visible | Adv.-diff. hidden | Burgers visible | Burgers hidden | Blood visible | Blood hidden |
|---|---|---|---|---|---|---|
| Mahalanobis, raw inputs | 0.94 | 0.47 | 0.52 | 0.47 | **0.99** | 0.52 |
| kNN cosine, memory key | **1.00** | 0.54 | 0.86 | 0.44 | 0.98 | 0.46 |
| Mahalanobis, global state | 0.98 | 0.48 | **0.89** | 0.47 | 0.96 | 0.51 |
| Plasmodial cosine (v0.6 → v0.7) | 0.98 → 0.95 | 0.47 | 0.42 → 0.82 | 0.47 | 0.64 → 0.86 | 0.49 |
| Plasmodial resistance | 0.98 | 0.48 | **0.89** | 0.43 | 0.81 | 0.46 |
| Ensemble variance | 0.43 | 0.49 | 0.82 | 0.52 | 0.62 | 0.48 |
| Site inspection (uses labels) | 0.92 | **0.89** | **0.89** | **0.68** | 0.57 | 0.52 |

**Reading.**
- The plasmodial memory fixes matter: in Burgers it goes from 0.42 to 0.82 (cosine) and 0.89
  (resistance); in blood from 0.64 to 0.86.
- **But the plasmodial memory does not beat a simple detector in the same space.** With a visible shift,
  kNN or Mahalanobis on model representations reach as high or higher. In blood and in
  advection-diffusion raw inputs suffice: those tests are easy. Burgers is the only domain
  where learned features are needed, which is why it should be the main domain of figure 3.
- Resistance beats cosine in Burgers (0.89 versus 0.82) and in advection-diffusion (0.98 versus
  0.95), and falls below in blood (0.81 versus 0.86). With one seed this cannot be decided; the
  default is still `cosine`.
- **With a hidden shift, no label-free detector works** (AUROC ≈ 0.5). Only site
  inspection detects it (0.89 and 0.68). This is what the paper can claim strongly.
- In blood, the Pries law is not detected even by inspection (0.52): the colony extrapolates well to that third
  model and the discrepancy is small compared with the typical error.

## What to simulate at equal budget (`exp_budget.py`, Burgers, seed 0)

4 rounds; pool per round of 24 known episodes and 6 new ones (high frequency); 4 simulations per
round for the baselines. Scalar error (MAE) and field error (relative L2) on the new cases.

| Strategy | Simulations | Scalars, new | Fields, new | Scalars, known |
|---|---|---|---|---|
| Initial | 0 | 1.436 | 6.09 | 0.307 |
| Random | 16 | 0.840 | 4.89 | 0.250 |
| Greedy novelty | 16 | 0.688 | **2.09** | 0.251 |
| Greedy value (the colony's signal, without bees) | 16 | **0.599** | 2.44 | **0.244** |
| Ensemble variance | 16 | 0.605 | 2.17 | 0.290 |
| Core-set | 16 | 0.724 | 2.58 | 0.273 |
| Colony | **3** | 0.997 | 6.58 | 0.257 |

**Reading.**
- Any informed strategy beats random with the same budget (0.60-0.72 versus 0.84).
  Greedy value and ensemble variance are tied.
- **The colony stops too early in Burgers.** Per simulation it chooses well: with 3 simulations its error
  (0.997) is lower than that of the greedy curve interpolated at 3 (1.18). But it stops after 3 and ends
  at 0.997 versus 0.599 for greedy with 16. Its fields get worse in the last round (4.88 → 6.58).
- Consequence for the paper: claim 3 does not hold today in Burgers. Before 10 seeds the
  stopping threshold must be revised (for example, requiring inspection to have seen the new region before
  stopping, or calibrating `min_value`), and savings and loss must be reported together.

## Pending

- 10 seeds on the cluster (`experiments/grid.py`), including `exp_few_shot.py` (not run here).
- Test the PDEBench reader and The Well converter with real files.
- MC dropout and MAML as baselines (not implemented).

---

# Results v0.6: model factory and the colony's stopping rule (25 November 2026)

48 tests pass. Synthetic data, 2 seeds, 4 rounds with up to 4 simulations per round.
Script: `experiments/exp_active_v06.py`, written with the Twin API (the same one that will be used with real data).

## Changes

1. **Model factory.** YAML configuration (`configs/`), domain registry, `Twin` class
   (train, calibrate, predict, propose, incorporate, save, load), command line
   (`python -m eho ...`) and new-domain template. A model for another disease or field is generated
   without touching the EHO code. The `.eho` file does not store the training data.
2. **Value by inspection.** Each simulated case is compared with what the colony predicted BEFORE
   learning it, and that error is stored with the case. A candidate is worth it if it is new **or** if the cases
   simulated near it came out badly: v = 1 − (1 − v_novelty)(1 − v_error).
3. **Scouts.** If the colony abstains, a candidate whose neighborhood has not yet been
   inspected is simulated. This way the colony stops simulating when it has checked that it predicts well, not when
   it simply does not know.

## Final error on new cases (scalars MAE; fields relative L2) and simulations used

| Run | Initial | Random | Colony v0.5 (novelty) | v0.6 without scouts | v0.6 with scouts |
|---|---|---|---|---|---|
| Adv.-diff. s0, fields | 5.08 | 2.57 (16 sim.) | 1.73 (10) | **1.38** (12) | 2.37 (7) |
| Adv.-diff. s1, fields | 4.77 | 2.82 (16) | 1.59 (8) | **1.50** (7) | **1.50** (9) |
| Blood s0, scalars | 0.081 | **0.036** (16) | 0.054 (1) | 0.054 (1) | 0.039 (4) |
| Blood s1, scalars | 0.093 | 0.036 (16) | 0.056 (6) | **0.035** (9) | 0.040 (8) |

Error on known cases: no relevant changes between strategies (advection-diffusion 0.46–0.49 in
fields, from 0.54–0.57 at the start; blood 0.020–0.038 in scalars, from 0.029–0.039).

## Reading

- **Value by inspection fixes premature stopping.** In 3 of 4 runs, v0.6 without scouts
  ends with less error on the new cases than v0.5 (in the fourth it ties). In blood s1 it matches random with
  9 simulations instead of 16. In advection-diffusion s0 it keeps simulating in the last round, when
  v0.5 had already stopped.
- **Cold start.** In blood s0 novelty never fires with polycythemia. Since nothing is
  simulated, there is no error to measure either, and the colony stays still (v0.5 and v0.6 without scouts:
  1 simulation in 4 rounds). Scouts solve it: with 4 simulations it goes down from 0.081 to 0.039,
  close to random with 16.
- **The price of exploring.** In advection-diffusion s0, the scouts spent two rounds on
  known candidates and the result got worse (2.37 versus 1.38). There is path dependence:
  each simulation changes the model and with it what the colony values afterwards.
- **Default: scouts = 1.** A colony that never learns the new is worse in the clinic than one
  that overspends in some rounds. With 2 seeds nothing more can be decided. Running 10 seeds on the
  cluster costs little and would settle it.


---

# Results v0.5: more robust colony, less forgetting and polycythemia (25 November 2026)

42 tests pass. Synthetic data, 2 seeds. Script: `experiments/exp_active_colony.py`.

## Changes

1. **Why the colony abstained (v0.4):** the agents split 2 against 2. One had its plasmodial memory
   full (512 nodes) and everything seemed known to it; another had no plasmodial memory and its
   distance to neighbors did not separate the new. Now all have plasmodial memory, and when it fills up
   it merges the most similar nodes instead of stopping growing. Novelty AUROC in advection-diffusion:
   1.00, 1.00, 0.99 and 0.23; the 3-against-1 majority is enough to decide.
2. **Less forgetting:** fitting with anchor λ Σ (w − w0)² (λ = 0.01) and replay of 60 randomly chosen
   episodes. In v0.4 replay took the first episodes, which were all from a single regime.
3. **Polycythemia as hard novelty in blood:** hematocrit from 0.55 to 0.70 (hyperviscosity), visible
   in the inputs. The novelty map detects it with AUROC from 0.80 to 0.97 and the initial error is 2 to 3
   times that on known cases.

## Active learning cycle (3 rounds, up to 4 simulations per round)

| Domain | Seed | Strategy | Simulations | New | New: scalars | New: fields | Known: fields |
|---|---|---|---|---|---|---|---|
| Advection-diffusion | 0 | Initial | — | — | 0.867 | 4.75 | 0.543 |
| | | Random | 12 | 2 | 0.756 | 2.96 | 0.461 |
| | | Average + anchor | 12 | 12 | 0.309 | 1.37 | 0.483 |
| | | Average without anchor | 12 | 12 | **0.279** | **1.36** | 0.515 |
| | | Colony + anchor | **5** | 5 | 0.443 | 1.58 | 0.475 |
| Advection-diffusion | 1 | Initial | — | — | 0.687 | 5.35 | 0.552 |
| | | Random | 12 | 3 | 0.633 | 3.83 | 0.474 |
| | | Average + anchor | 12 | 12 | 0.284 | 1.39 | 0.485 |
| | | Average without anchor | 12 | 11 | **0.280** | **1.29** | 0.511 |
| | | Colony + anchor | **4** | 4 | 0.455 | 2.72 | 0.483 |
| Blood (polycythemia) | 0 | Initial | — | — | 0.048 | 0.149 | 0.076 |
| | | Random | 12 | 2 | 0.033 | 0.103 | 0.059 |
| | | Average + anchor | 12 | 8 | **0.028** | **0.091** | 0.060 |
| | | Average without anchor | 12 | 12 | 0.033 | 0.091 | 0.067 |
| | | Colony + anchor | **3** | 3 | 0.034 | 0.121 | 0.059 |
| Blood (polycythemia) | 1 | Initial | — | — | 0.097 | 0.186 | 0.077 |
| | | Random | 12 | 3 | 0.043 | 0.111 | 0.064 |
| | | Average + anchor | 12 | 6 | 0.035 | 0.110 | 0.062 |
| | | Average without anchor | 12 | 5 | **0.034** | **0.109** | 0.069 |
| | | Colony + anchor | 1 | 0 | 0.077 | 0.159 | 0.061 |

**Reading.**
- **Choosing the new works in both domains.** With polycythemia, the novelty average lowers the scalar
  error on the new cases from 0.048-0.097 to 0.028-0.035, almost to the level of the known ones; random, to 0.033-0.043.
- **The anchor reduces forgetting.** The field error on known cases improves instead of getting worse (advection-
  diffusion: 0.54-0.55 → 0.48; in v0.4 it rose to 0.65-0.72). Without anchor, 0.51. The cost is small on the
  new cases (scalars 0.309 versus 0.279 in one seed).
- **The colony now decides, but stops too early.** It almost always chooses new cases and in
  advection-diffusion achieves about 85 % of the improvement with 5 simulations instead of 12 (seed 0).
  But as soon as its memory records the first new cases, that type no longer seems new to it
  even though the model still predicts it badly. In blood, seed 1, it stopped after a single simulation.
- **Lesson:** novelty is not the same as error. The stopping rule must combine novelty with
  site inspection (the error on the newly simulated cases), like a bee that goes back to evaluate
  the site before it stops dancing.

---

# Results v0.4: what to simulate next, decided by the colony (25 November 2026)

41 tests pass. Synthetic data, 2 seeds. Script: `experiments/exp_active_colony.py`.

## Finding 1: disagreement among experts does not work as value; plasmodial memory does

To choose what to simulate, each agent needs to estimate the value of a candidate with a
common criterion. We tested two signals to distinguish new candidates from known ones (AUROC per agent):

| Signal | Advection-diffusion (high frequency) | Blood (D = 3-5.5 μm) |
|---|---|---|
| Disagreement among the agent's experts | 0.00-0.46 | 0.11-0.73 |
| Plasmodial memory novelty | **1.00** | **0.80** |
| Distance to 5 neighbors (global state) | 0.30-0.73 | 0.99-1.00 |

The experts agree with overconfidence out of distribution: the high-frequency modes
decay almost to zero and all predict "almost nothing". The plasmodial memory does know which regions it has already
covered. `NoveltyValue` uses that novelty (or the distance to neighbors if the agent has no plasmodial
memory) on an absolute scale: the typical is worth ≈ 0.02 and the new approaches 1.

## Finding 2: with many equally good options, the colony gets stuck

With 6 or 8 almost equally valuable candidates, cross-inhibition suppresses all of them and only
8-12 % of the scouts commit; with 2 or 3 it decides. Bees avoid this because they
discover few sites at a time. Now the colony decides among the best 3 of each turn.

## Active learning cycle: 3 rounds, up to 4 simulations per round

30 candidates per round (24 known, 6 new). Mean error of the 4 agents with 2 context
examples, after the last round.

| Domain | Seed | Strategy | Simulations | New | Fields, new | Scalars, new | Fields, known |
|---|---|---|---|---|---|---|---|
| Advection-diffusion | 0 | Initial | — | — | 5.18 | 0.77 | 0.53 |
| Advection-diffusion | 0 | Random | 12 | 2 | 3.64 | 0.73 | 0.50 |
| Advection-diffusion | 0 | Novelty average | 12 | 12 | **1.65** | **0.28** | 0.65 |
| Advection-diffusion | 0 | Colony | 0 | 0 | 5.18 | 0.77 | 0.53 |
| Advection-diffusion | 1 | Initial | — | — | 5.93 | 0.66 | 0.56 |
| Advection-diffusion | 1 | Random | 12 | 3 | 3.29 | 0.61 | 0.62 |
| Advection-diffusion | 1 | Novelty average | 12 | 12 | **1.13** | **0.25** | 0.72 |
| Advection-diffusion | 1 | Colony | **4** | 4 | 1.29 | 0.39 | 0.74 |
| Blood | 0 | Random | 12 | 2 | 0.079 | 0.029 | 0.071 |
| Blood | 0 | Novelty average | 12 | 11 | 0.085 | 0.035 | 0.069 |
| Blood | 0 | Colony | 8 | 7 | 0.073 | 0.040 | 0.075 |
| Blood | 1 | Random | 12 | 3 | 0.071 | 0.035 | 0.069 |
| Blood | 1 | Novelty average | 12 | 12 | 0.071 | 0.033 | 0.091 |
| Blood | 1 | Colony | 9 | 8 | 0.069 | 0.038 | 0.078 |

**Reading.**
- **Choosing by novelty works.** In advection-diffusion, simulating the new lowers the error in
  new conditions from 5.2-5.9 to 1.1-1.6; random, with the same budget, only to 3.3-3.6.
  The price is some forgetting on the known (fields 0.53-0.56 → 0.65-0.72).
- **The colony can save compute.** In seed 1 it achieved almost all of the improvement (1.29 versus 1.13)
  with 4 simulations instead of 12 and then decided to stop: after consolidating its memory, the new no longer
  seemed new to it. In seed 0 it abstained from the start and learned nothing: the value
  threshold is not yet robust.
- **In blood the choice matters little:** the model already extrapolates well to 3-5.5 μm tubes, and the
  three strategies end with similar errors.

## What comes next

1. Make the colony's value threshold robust (avoid the total abstention of seed 0),
   for example by calibrating q90 with candidates and not only with validation.
2. Reduce forgetting of the known when learning the new (more replay or memory consolidation).
3. Test on a case where the new is hard in blood (for example, another disease).

---

# Results v0.3: episode-indexed memory, calibrated and diverse colony (25 November 2026)

Same protocols as v0.2 (below). 38 tests pass. Synthetic data; 3 seeds in F, 2 in G.

## F (v0.3). Few-shot with episode-indexed long-term memory

| Domain | Variant | Scalars, k = 5 | Fields, k = 5 | Change versus v0.2 |
|---|---|---|---|---|
| Advection-diffusion | Full memory | 0.105 ± 0.024 | 0.557 ± 0.034 | Improves (v0.2: 0.129 and 0.644); scalars at the oracle level (0.100) |
| Advection-diffusion | Episodic memory | 0.118 ± 0.019 | **0.489 ± 0.039** | Still the best in fields |
| Advection-diffusion | No memory | 0.131 ± 0.025 | 0.661 ± 0.025 | — |
| Blood | Full memory | 0.017 ± 0.007 | 0.051 ± 0.005 | Same or somewhat worse (v0.2: 0.013), within noise |
| Blood | Fine-tuning (gradient) | **0.0097 ± 0.0007** | **0.024 ± 0.001** | — |
| Blood | No memory | 0.029 ± 0.001 | 0.061 ± 0.016 | — |

**Reading.** Indexing the long-term memories by episode fixes the v0.2 problem in
advection-diffusion: full memory no longer gets in the way and its scalars match the oracle. In
blood it adds nothing; there full memory halves the error compared with having no memory,
but fine-tuning with 5 examples is still better.

## G (v0.3). Colony with calibrated quorum (target coverage 80 %), diverse versus homogeneous

Error relative to the colony's tolerance. "Outside" = extreme regime (advection-diffusion) or
new geometry with D = 3-5.5 μm (blood).

| Domain | Seed | Colony | Rule | Coverage | Error of accepted | Accepted inside | Accepted outside |
|---|---|---|---|---|---|---|---|
| Advection-diffusion | 0 | Diverse | Inspection + quorum | 0.38 | 0.78 | 0.76 | **0.01** |
| Advection-diffusion | 0 | Diverse | Weighted average | 0.40 | 0.83 | 0.80 | 0.00 |
| Advection-diffusion | 0 | Diverse | Agreement only | 0.51 | 1.23 | 0.83 | 0.19 |
| Advection-diffusion | 0 | Homogeneous | Inspection + quorum | 0.39 | 0.91 | 0.71 | 0.08 |
| Advection-diffusion | 1 | Diverse | Inspection + quorum | 0.40 | 0.88 | 0.74 | **0.06** |
| Advection-diffusion | 1 | Diverse | Weighted average | 0.28 | 0.82 | 0.55 | 0.00 |
| Advection-diffusion | 1 | Homogeneous | Inspection + quorum | 0.52 | 0.93 | 0.86 | 0.17 |
| Blood | 0 | Diverse | Inspection + quorum | 0.82 | 0.43 | 0.87 | 0.78 |
| Blood | 0 | Diverse | Weighted average | 0.90 | 0.36 | 0.85 | 0.95 |
| Blood | 0 | Homogeneous | Inspection + quorum | 0.48 | 0.73 | 0.71 | 0.24 |
| Blood | 1 | Diverse | Inspection + quorum | 0.79 | 0.63 | 0.76 | 0.81 |
| Blood | 1 | Diverse | Weighted average | 0.75 | 0.54 | 0.75 | 0.75 |
| Blood | 1 | Homogeneous | Inspection + quorum | 0.80 | 0.63 | 0.83 | 0.78 |

**Reading.**
- **The calibrated quorum works:** in-distribution acceptance stays between 71 % and 87 %,
  close to the 80 % target (in v0.2 the fixed quorum accepted between 3 % and 23 %).
- **Site inspection is still what is decisive:** versus "agreement only", it reduces the error on the
  accepted (0.78-0.88 versus 1.13-1.23) and almost eliminates out-of-distribution cases in advection-diffusion.
- **Diversity helps in advection-diffusion** (outside accepted: 1-6 % versus 8-17 % for the
  homogeneous one). In blood the effect is mixed: the diverse colony with two simulators is much better in
  seed 0 (error 0.43 versus 0.73) and the same in seed 1.
- **The new geometry in blood is accepted** (75-81 %) and without much more error: the model extrapolates
  reasonably to 3-5.5 μm tubes, so rejecting it would not be correct here.
- **The colony does not beat the weighted average with the same signal.** Its value is calibrated
  abstention and the decision framework; accuracy is similar.
- **Choosing the next experiment still does not work:** the colony abstains in 9-10 of 10
  rounds (the agents do not agree on which candidate is most valuable) and the average picks the new
  geometry 30 % of the time (random: 20 %). A common value signal is needed, for example the expected
  information gain about the hidden parameters.

---

# Results v0.2: general framework with memory and colony (25 November 2026)

Synthetic data, 2-core CPU, 3 seeds (2 in the colony). Scripts in `experiments/`;
numbers in `results/central_fewshot_*.json` and `results/colony_s*.json`. 35 tests pass.

## F. Few-shot adaptation (memory), new episodes from an intermediate regime

Each test episode (a new patient or fluid) has hidden parameters. k labeled
examples from the same episode are given and the error is measured on the rest. "Fine-tuning" trains
a copy of the model without memory with those k examples (30 gradient steps per episode).

**Blood** (trained on healthy and T2D, tested on prediabetes). Scalar error (log η and δ/R):

| Variant | k = 0 | k = 2 | k = 5 | Fields, k = 5 |
|---|---|---|---|---|
| No memory | 0.029 ± 0.002 | 0.029 ± 0.002 | 0.029 ± 0.001 | 0.061 ± 0.016 |
| Fine-tuning (gradient) | — | 0.020 ± 0.001 | **0.0097 ± 0.0007** | **0.024 ± 0.001** |
| Episodic memory | 0.037 ± 0.018 | 0.039 ± 0.014 | 0.039 ± 0.014 | 0.057 ± 0.006 |
| Full memory | 0.031 ± 0.010 | **0.014 ± 0.003** | 0.013 ± 0.004 | 0.048 ± 0.010 |
| Oracle (sees θ) | 0.007 ± 0.002 | | | 0.039 ± 0.004 |

**Advection-diffusion** (trained on diffusive and advective, tested on mixed):

| Variant | Scalars, k = 5 | Fields, k = 0 | Fields, k = 5 |
|---|---|---|---|
| No memory | 0.131 ± 0.025 | 0.673 ± 0.026 | 0.661 ± 0.025 |
| Fine-tuning (gradient) | 0.136 ± 0.003 | | 0.664 ± 0.021 |
| Episodic memory | **0.103 ± 0.004** | 0.630 ± 0.014 | **0.520 ± 0.031** |
| Full memory | 0.129 ± 0.062 | 0.688 ± 0.036 | 0.644 ± 0.023 |
| Oracle (sees κ and c) | 0.100 ± 0.009 | 0.470 ± 0.068 | 0.458 ± 0.065 |

**Reading.**
- Memory allows adapting without retraining. In blood, with 2 examples full memory
  halves the scalar error (0.029 → 0.014) and beats fine-tuning with 2 examples (0.020).
  With 5 examples, fine-tuning wins (0.0097 versus 0.013), and also in fields.
- In advection-diffusion, episodic memory is the best variant: with 5 examples its scalar error
  (0.103) matches the oracle's (0.100) and it reduces the field error from 0.66 to 0.52. Fine-tuning does not
  help here.
- Full memory (with the long-term memories) helps in blood but not in advection-diffusion,
  where it adds variance. The long-term memories store population regularities; they do not
  distinguish episodes whose hidden parameters are not visible in the inputs.

## G. Colony of 4 models (advection-diffusion, out of distribution = extreme regime)

| Seed | Rule | Coverage | Error on accepted | Accepted inside | Accepted outside |
|---|---|---|---|---|---|
| 0 | Colony (agreement only) | 0.68 | 1.51 | 0.79 | 0.56 |
| 0 | Average, same coverage | 0.68 | 1.48 | 0.78 | 0.57 |
| 0 | **Colony with context inspection** | 0.23 | 0.61 | 0.45 | **0.00** |
| 0 | Weighted average with the same signal | 0.23 | **0.58** | 0.45 | 0.00 |
| 1 | Colony (agreement only) | 0.13 | 1.86 | 0.16 | 0.11 |
| 1 | Average, same coverage | 0.13 | 0.89 | 0.23 | 0.03 |
| 1 | **Colony with context inspection** | 0.03 | **0.70** | 0.05 | 0.01 |
| 1 | Weighted average with the same signal | 0.05 | 0.83 | 0.10 | 0.00 |

Errors relative to the colony's tolerance (typical validation error × 2).

**Reading.**
- **Agreement alone is not enough:** the four agents are wrong together out of distribution
  (groupthink) and the colony accepts more than half of those cases.
- **Memory novelty does not detect the new here** (AUROC 0.44 to 0.50): an extreme fluid looks
  the same in the inputs; it differs only in its hidden parameters.
- **Inspecting the site does work:** each agent predicts the labeled context examples and,
  if it fails, lowers its vote. That error detects out-of-distribution cases with AUROC from 0.81 to 1.0 in 7 of 8
  agents. With that signal, the colony rejects almost everything out of distribution and the error on the
  accepted drops from 1.5 to 0.6-0.7.
- **The gain comes from the signal, not from the bee rule:** a weighted average with the same
  signal achieves the same in one seed; the colony wins in the other. And the colony is very conservative
  (it accepts 3-23 %): the quorum must be calibrated.
- **Choosing the next experiment did not work in this domain:** without labels, new candidates
  cannot be distinguished by their inputs. Colony selection needs a domain where
  novelty is visible in the inputs (for example, new geometries).

## What comes next (v0.2)

1. Calibrate the colony's quorum for a target coverage (for example 80 %).
2. Real diversity among agents: different simulators (Mirheo versus HemoCell), different data.
3. Long-term memories indexed by episode (not only by input) so that they distinguish patients.
4. Repeat F and G with 5 seeds and on real DPD data.

---

# Results v0.1 with synthetic data (24 November 2026)

All numbers come from `results/*.json` and are reproduced with the scripts in `experiments/`.
2-core CPU; each experiment takes 1 to 6 minutes. **These are synthetic 2D data, not DPD.**
Mean ± standard deviation across seeds.

## Mathematical guarantees (18 tests, `tests/test_guarantees.py`): all pass

| Guarantee | Result |
|---|---|
| Prop. 1: the Hopfield energy decreases at each step | Yes, 5 seeds × 30 steps |
| Prop. 2: Lotka-Volterra V(n) decreases | Yes, with dt = 0.05 and with the training dt = 0.2 (50 communities) |
| Prop. 3: dissipation ≥ 0, Φ convex, η_rel ≥ 1, monotonic flow curve | Yes |
| GENERIC: L antisymmetric, M symmetric PSD, L∇S = 0, M∇E = 0, dE/dt = 0, dS/dt ≥ 0 | Yes |
| Microvascular network: conservation of plasma and red blood cells | Maximum residual ≈ 1e-12 (machine precision) |
| Plasma viscosity monotonic per component; missing data not imputed | Yes |

## B. Continual learning: healthy → prediabetes → T2D (3 seeds)

Total error (fields + log η + δ/R) on each task after each stage. Both models receive the
same replay (40 samples per previous task).

| Model | After | Healthy | Prediabetes | T2D |
|---|---|---|---|---|
| Full EHO | healthy | 0.237 ± 0.158 | 0.257 ± 0.180 | 0.301 ± 0.198 |
| Full EHO | prediabetes | 0.073 ± 0.020 | 0.074 ± 0.018 | 0.089 ± 0.018 |
| Full EHO | T2D | **0.058 ± 0.016** | **0.057 ± 0.013** | **0.054 ± 0.016** |
| No ecology | healthy | 0.130 ± 0.048 | 0.141 ± 0.031 | 0.162 ± 0.014 |
| No ecology | prediabetes | 0.068 ± 0.007 | 0.067 ± 0.008 | 0.082 ± 0.013 |
| No ecology | T2D | 0.091 ± 0.028 | 0.087 ± 0.033 | 0.080 ± 0.023 |

**Reading.** At the end of the sequence, the EHO with ecology has between 30 % and 35 % less error. Without ecology,
the error on healthy rises from 0.068 to 0.091 when training on T2D (forgetting); with ecology it keeps going down.
Weak point: in the first stage the full EHO is slower and unstable (0.237 ± 0.158), because
the first extinctions and invasions perturb training when there are still few data.

## A. Static task (3 seeds)

Test error (600 mixed samples). Fields = relative L2 of velocity and φ.

| n training | Model | Fields | log η (MAE) | δ/R (MAE) |
|---|---|---|---|---|
| 150 | Full EHO | 0.062 ± 0.012 | 0.020 ± 0.004 | 0.0083 ± 0.0015 |
| 150 | EHO without memory | **0.046 ± 0.007** | 0.019 ± 0.008 | 0.011 ± 0.002 |
| 150 | EHO without ecology | 0.077 ± 0.025 | 0.031 ± 0.014 | 0.016 ± 0.012 |
| 150 | Baseline MLP | 0.092 ± 0.001 | **0.008 ± 0.001** | **0.0043 ± 0.0003** |
| 600 | Full EHO | 0.049 ± 0.009 | 0.015 ± 0.005 | 0.0063 ± 0.0017 |
| 600 | EHO without memory | **0.039 ± 0.010** | 0.022 ± 0.012 | 0.017 ± 0.017 |
| 600 | EHO without ecology | 0.048 ± 0.004 | 0.016 ± 0.004 | 0.0069 ± 0.0008 |
| 600 | Baseline MLP | 0.085 ± 0.003 | **0.010 ± 0.003** | 0.0058 ± 0.0029 |

**Reading.** The EHO variants predict the fields with between 45 % and 55 % of the MLP's error. On the
scalars the MLP wins, because here they are smooth functions of 7 inputs. The calibrated memory reduces
the scalar error and its variation (log η at 600: 0.015 ± 0.005 versus 0.022 ± 0.012 without memory), but
it uses 20 % of the data for calibration and that costs accuracy in fields.

## C. Microvascular network with the learned viscosity

4-level tree (16 terminal branches), same pressure drop.

| | Healthy | T2D |
|---|---|---|
| Total flow (arbitrary units) | 561.7 | 479.5 |
| Flow drop of T2D versus healthy | | 14.6 % |
| Coefficient of variation of terminal perfusion | 0.186 | 0.185 |
| Maximum mass / cell residual | 7e-13 / 1e-14 | 1e-12 / 0 |

Heterogeneity does not change because the neural phase-separation correction is not yet
trained (the dataset of cell-resolved bifurcations is missing).

## D. Inverse inference by flow matching (150 synthetic patients)

The EHO is the simulator used to train the posterior; it is evaluated with observations from the "true"
simulator. It includes the model discrepancy (mean bias + variance) measured on 500 cases.

| Parameter | Coverage of the 90 % interval | Median error | Interval width | Prior width |
|---|---|---|---|---|
| Stiffness s | 95 % | 0.029 | 0.15 | 0.80 |
| Aggregation a | 98 % | 0.105 | 0.54 | 0.80 |
| Volume deficit v | 94 % | 0.123 | 0.52 | 0.71 |
| Plasma factor p | 87 % | 0.153 | 0.57 | 0.70 |

In a previous run without the discrepancy correction, the coverage of stiffness was 68 % to 71 %.
The parameter p does not affect the relative viscosity in these data and its posterior stays close to the prior.

## E. What to simulate next (2 seeds, 120 initial samples + 3 rounds of 60)

| Strategy | Relative DPD cost | Fields | log η | δ/R |
|---|---|---|---|---|
| Random | 626 | 0.061 | **0.022** | **0.0065** |
| Acquisition (novelty + disagreement)/cost | **286** | **0.058** | 0.025 | 0.0084 |
| Reinforcement policy (REINFORCE) | **279** | 0.094 | 0.025 | 0.012 |

Acquisition achieves a similar error with 46 % of the compute. The reinforcement policy,
simplified, does not yet beat the fixed rule. With 2 seeds the result is indicative.

## Code review (24 November)

Bugs found and fixed before this run:

1. When training a mutant, the optimizer also moved the keys of the resident experts and the
   niche center was updated with biased samples. Now only the mutant and its key move.
2. The extinction rule extinguished no one if fewer than 2 species remained. Now the 2
   most abundant survive.
3. In active learning, novelty could be negative and dividing it by the cost favored
   expensive simulations. Now it is shifted to positive values.

Known pending items (they are not bugs, they are unimplemented parts):

- The external memory does not enter the Hopfield energy (only the readout and novelty).
- Fossils are stored, but not yet recovered as seeds for mutants.
- The microvascular network is not differentiable end to end (phase separation goes through
  type conversions); implicit differentiation is missing.
- The blood panel encoder, the plasma viscosity and the GENERIC cell are tested, but
  not connected to EHO training.

## What comes next

1. Replace the synthetic data with DPD (Mirheo/LAMMPS) using `eho/data/dpd_io.py`.
2. A longer warm-up period in the first task, to avoid the initial instability.
3. Test the ecology with a stronger distribution shift: bifurcations or sepsis with leukocytes.
4. Train phase separation with bifurcation simulations.
5. Replace REINFORCE with DAD or RL-DAD and penalize lack of coverage of the design space.
6. Five seeds or more before reporting any figure in a paper.
