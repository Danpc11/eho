# Changelog

Version history of the repository, from the most recent to the oldest. Each entry says what changed
in the code; the numbers and their interpretation are in `RESULTS.md`, and what is missing in
`docs/archive/AUDIT_v0.10.md`. Dates are in 2026.


## 0.12.3 (8 December 2026): audit before submission

Code (`eho/`), from an independent audit; none changes a confirmatory result:
- `ContextSentinel.fit` drops non-finite calibration scores (kept, they sorted last and made later p-values too
  small); the number dropped is recorded. A NaN score at deployment still counts as an alarm.
- `BayesCertificate.accept` compares the support with the threshold in double precision, as calibration does.
- `predict_bayes` builds the posterior with the protocol the certificate was calibrated with (`needs_fields`),
  not with `cert.use_fields`, which could differ when the calibration data had no fields.
- A model loaded from a deployment file refuses to calibrate: its training data are not in the file, so the
  calibration patients could not be checked against them.
- A negative output index for `failure` is rejected; `eig` uses a relative jitter on the right device; a warning
  when a memory saved before v0.12.2 has no record of its fitting data, and when `design_measurements` is used
  with a field memory (it uses the scalar posterior only).
- `provenance()` marks a run as having unconfirmed changes also when an untracked `.py` file exists in the
  source folders.
- New tests: `tests/test_v0123_audit.py`.

Analysis and experiments:
- `analysis/stats.py --h1-sensitivity`: post hoc H1 sensitivity analysis without the seeds on which a base
  failed to train (unadapted error above twice the median of the ensemble base): 17 of 19 pairs non-inferior or
  better; glucose with FNO and with Transolver no longer meet the margin (`results/confirmatory/h1_sensitivity.json`).
- `exp_real_cgmacros.py`: the fine-tuning grid (now 0-100 steps, three learning rates) is chosen on training
  participants held out from an auxiliary base (nested), not on participants the base was trained on; a
  last-meal baseline; paired comparison over participants with a bootstrap CI (aggregates only; per-participant
  errors are written under the ignored `runs/`). Output `real_cgmacros_v0123_s*.json`. No default data path.
- `exp_cgmacros_naive.py`: model-free baselines (patient mean, last meal) on the same queries.
- `.gitignore` excludes `*.pt`, `*.npz`, `*.csv`, `*.parquet` (derived real data).
- `pyproject.toml`: SPDX licence expression, build-system table, `paper` extra (matplotlib).

Results and repository:
- CGMacros rerun from the clean commit a38cf55 (`real_cgmacros_v0123_s*.json`, participants pooled in
  `real_cgmacros_v0123_participants.json`, `analysis/cgmacros_participants.py`); Fig. 5 and Extended Data Fig. 3
  read these files; Fig. 5b shows paired differences over the 45 participants with bootstrap CIs.
- `REPRODUCE.md` (command behind every figure and table), `experiments/README.md` (which scripts the paper uses);
  earlier audits and internal manuscript reviews moved to `docs/archive/`.

Paper: abstract rewritten (150 words; fine-tuning comparison first, PDE non-certification stated, real data marked
exploratory); FNO with out-of-bag selection reported with the decision rule that Fig. 3c draws (4 of 20 seeds
certified, 7 failures among 74 accepted); Fig. 4b shows the context sentinel that the composite rule uses,
besides the held-out-measurement and ensemble sentinels, and the text reports all four domains; Fig. 2 and
Extended Data Table 1 show the H1 sensitivity analysis.

## v0.12.2 (7 December 2026): external code review and theory review
Code review (all four P1 findings reproduced on v0.12.1 and covered by `tests/test_v0122_review.py`, which fails on
the old code):
- `BayesCertificate.fails`: a non-finite prediction or truth counts as a failure (before, `NaN > tolerance` was
  False, so missing values counted as successes in the calibration).
- `BayesCertificate.support`/`accept`: non-finite uncertainty or prediction is never accepted; with the composite
  rule a missing or NaN sentinel p-value counts as an alarm (fail-safe).
- `Twin.calibrate_bayes` / `calibrate_bayes_sentinel` refuse calibration, reference or sentinel sets that share
  episodes or samples with the data the Bayesian memory was fitted on (hashes stored with the memory, both formats).
- `Twin.predict_bayes`: the certificate accepts only under the calibrated protocol: measured fields present and
  finite when it was calibrated with fields, finite context scalars, same observation model
  (`certificate_protocol_met` in the output).
- Packaging: the preregistration files are installed as `eho.configs` (the wheel had none); `eho/preregistration.py`
  falls back to them.
- `experiments/exp_real_cgmacros.py`: the context is the participant's FIRST k meals (it was k random meals, so a
  later meal could predict an earlier one); every method, including the base and tuned fine-tuning, is evaluated
  per meal on the same queries (meals 6 onwards) for every k (before, base and fine-tuning were averaged per fold on
  their own random splits); fine-tuning is per patient with the grid chosen under the same protocol; coverage is
  reported per output (`coverage_95_2h`, `coverage_95_iAUC`; it mixed both). New comparator: offset (base + mean
  residual of the context meals). Output: `results/real_cgmacros_v0122_s*.json`; the v0.12.1 files stay as they were.
  The confirmatory simulation results are unaffected (no NaN in the simulators; their splits were already disjoint).

Theory review (`docs/THEORY.md`):
- §2.5 (new) Proposition 4: expected gain of a target prediction, Δ(x*, C) = tr[J*(I − Σ_C)J*ᵀ], with proof;
  `BayesianMemory.expected_gain`; Monte Carlo test; tested against the realized gain on CGMacros.
- §2.2 observation model: `observation="independent"` (preregistered, default) or `"curve"` (a measured curve's own
  summaries add no information; a separate scalar reading does). `fit_bayes_field_memory(observation=...)`,
  `Twin.fit_bayesian_memory(observation=...)`, saved in both formats. Decisive test in `tests/test_v0122_theory.py`.
- §3 certified event: `BayesCertificate(failure="mean"|"max"|j)`, `Twin.calibrate_bayes(failure=...)` (default
  "mean", preregistered, same fingerprints). `experiments/exp_failure_rule.py` (exploratory, seeds 3001-3015, reported in `RESULTS.md` and Extended Data Fig. 2).
- §4 the LTT theorem is stated with its protocol (i.i.d. patients, calibration independent of fitting, context and
  query rules, observation model, event).
- §5 the conditional false-alarm rate of the sentinel is Beta(ℓ, n + 1 − ℓ) (the parameters were swapped).
- §1.1 Proposition 1: energy descent is proven in continuous time and for `step_mode="armijo"`; with a fixed step it
  is not guaranteed.
- Paper: real-data section, Fig. 5 and Extended Data Table 3 redone with the corrected protocol; Methods state Δ, the
  observation model and the certified event.

Repository review (after the two reviews above):
- `BayesCertificate`: the threshold grid is always clamped above the alarm value, and `accept` also requires a finite
  uncertainty, so an alarm can never pass as a calibrated threshold.
- `Twin.calibrate_bayes` with a calibration file splits it by patient (seed 12345) into the sentinel half and the
  certificate half, as with generated data (before, both used the same patients).
- NaN errors count as failures in `colony.py` (LTT and fallback) and in `exp_composite_rule.py` metrics.
- `_compat`: datasets are returned as plain dicts (the bilingual wrapper broke `torch.save(weights_only)`); the CLI
  `predict -o` saves only tensors.
- `analysis/stats.py`: the non-inferiority line tests H1 at k = 2, as preregistered (k = 5 reported as secondary);
  18 of 19 predictor–domain pairs non-inferior on `results/confirmatory`.
- `exp_real_cgmacros.py`: participants with no meal after the context window are skipped.
- The χ²_r/r null of the latent score holds exactly only without tempering (docstring and paper qualified).
- Paper: three preregistration deviations made explicit (reference set of 12, H2 signal, H3 metric); figure and
  caption counts corrected. `RESULTS.md` notes that part B of `exp_twin_bayes` is not a paired comparison.

Figures and presentation:
- Fig. 1 redrawn: the patient's latent state before and after two meals (posterior ellipse), the decision flow, and
  the example meal with the population and memory 95% bands. `exp_example_patient.py` now also saves the prior band,
  the posterior (m, Σ) and the Learn-then-Test scan (rerun, seed 3000). The scan was not drawn: with 3 grid thresholds
  and no failures among accepted it shows nothing.
- Algorithm 1 (fit, calibrate, predict) in Methods.
- Fig. 4b as points with 95% intervals; Fig. 5 with a one-row legend, bases as marker shapes and two-colour coverage.
- Extended Data Figs. 1-3: adaptation for every base predictor; the certified event (exp_failure_rule, 15 seeds);
  Δ against the realized gain on CGMacros (per-seed aggregates only).

## v0.12.1 (4 December 2026): corrections after the confirmatory analysis
- `BayesSentinel(score=...)` (gpib-07): `scalars` (default, unchanged, same fingerprints), `fields`, `scalars+fields`, `latent` (how atypical the patient's inferred state is, χ²_r / r under the prior) and `all` (residual and latent conformal tests, Bonferroni). Exposed in `Twin.calibrate_bayes_sentinel(score=...)` and `python -m eho memory --sentinel-score`; saved in both formats. `experiments/exp_sentinel_fields.py`.
- `exp_twin_bayes` calibrates its certificates with the preregistered absolute tolerance, risk and δ.
- Exploratory runs on new seeds (2000-2009): exp_twin_bayes corrected, FNO + OOB in the PDEs, sentinel scores (`RESULTS.md`).
- Stale line about the glucose addendum in `RESULTS.md` corrected.
- 5 new tests (`tests/test_sentinel_scores.py`).

## v0.12.0 (4 December 2026): glucose as the main clinical case, and the confirmatory analysis
- `eho/domains/glucose.py`: the Dalla Man 2007 meal model of the glucose-insulin system (equations and the normal and T2D parameter sets as in BioModels BIOMD0000000379). Each episode is a patient, each sample a meal (carbohydrates and speed); outputs are clinical: glucose 2 h after the meal, 0-2 h incremental AUC and the 0-4 h CGM curve. Regimes healthy, prediabetes, t2d; hidden shift insulin_deficient; visible shift: very large meals.
- `configs/preregistration_glucose.yaml`: preregistration addendum for the new domain (same rule for the tolerance), confirmed on 4 December 2026. `for_domain` reads addenda; the fingerprint covers both files.
- Real patients: `scripts/prepare_cgmacros.py` (CGMacros, PhysioNet; the data stay outside the repository) and `experiments/exp_real_cgmacros.py` (exploratory: cross-validation by participant; memory vs population mean, patient mean, base and tuned fine-tuning; out-of-distribution test).
- `experiments/grid.py`: `composite` experiment (H3).
- Confirmatory campaign: 120 runs (3 experiments x 4 domains x seeds 1000-1009) with `EHO_DEFINITIVE=1`; results in `results/confirmatory/` and `RESULTS.md`.
- Found while analysing: `exp_twin_bayes` calibrates its certificates with the default relative tolerance, not the preregistered one; H2 is taken from `exp_composite_rule`.
- `docs/PAPER.md`: objective, story, evidence and structure of the paper.
- 3 new tests in `tests/test_glucose.py`.

## Preregistration confirmed (4 December 2026)
- `configs/preregistration.yaml` is confirmed by the author (`confirmed: true`); fingerprint `70e19ed8…`. Tolerances, risk, δ, test population and calibration sizes as proposed in v0.10.4.
- Confirmatory seeds are new (1000-1009): 0-9 and 100-102 were already used in exploratory runs.
- The objective and hypotheses are rewritten for the focus of the paper since v0.10.4 (H1 adaptation, H2 certified abstention, H3 out of distribution); the stopping rule moves to secondary.

## v0.11.1 (3 December 2026): epoch selection on out-of-bag episodes
- `training.epoch_selection: last | oob` (default `last`, as before). With `oob`, each operator agent (`model.predictor` other than `eho`) keeps the epoch with the lowest loss on its out-of-bag episodes, the ones its bootstrap left out (needs `colony.bootstrap < 1`). The chosen epoch is saved in `hive_info["best_epoch"]`.
- `fit_operator(..., val=...)` records `val_loss` per epoch and restores the best state; new helper `operator_loss`.
- `experiments/exp_composite_rule.py`: `EHO_EPOCH_SELECTION`; it saves the chosen epochs and the per-output failures of the memory (`memory_failure_by_output`: P(err_j > tol_j) and median err_j / tol_j). The suffix `_oob` is added to the file name.
- Full runs (10 seeds, Burgers and advection-diffusion, EHO / FNO / FNO + OOB) in `RESULTS.md`.
- 3 new tests in `tests/test_epoch_selection.py`.

## v0.11.0 (3 December 2026): English translation
- The whole repository is translated from Spanish to English: code, API, CLI, config keys, documentation and file names.
- The Spanish names remain as aliases (modules, classes, functions/methods, config keys and values, CLI commands and options, environment variables): saved models and old configs still load.
- The keys of the results JSON files are translated.
- No change in behaviour or numbers. Checked with a model saved by v0.10.4 in both formats (safe and pickle): it loads, gives the same predictions and the certificate accepts the same queries.
- Files written up to v0.10.4 are read through `eho/_compat.py`: old module paths (`eho.gemelo`, `eho.dominios.sangre`, ...) forward to the new ones; attribute, method and keyword names fall back from Spanish to English; result dicts answer the old keys (`r["escalares"]`); configs and saved states are translated on load; a custom unpickler maps old classes and attributes. The map is `eho/aliases_es.json`.
- Certificates and sentinels saved by v0.10.4 were fingerprinted with the Spanish protocol description. On load, a fingerprint is re-bound to the English description only if it matches the old one for exactly the same agents and memory (`rebind_legacy_fingerprints`); otherwise they stay invalid, as before.
- New ids: safe format `eho-safe-1` (`eho-seguro-1` still read); patient states `compatible` / `out_of_distribution` / `insufficient_evidence`; domain `blood` (was `sangre`) and `advdiff1d` (was `edp1d`); regimes `healthy`, `t2d`, `diffusive`, `advective`, `mixed`, `viscous`, `low_viscosity`, `intermediate`, `extreme`.
- Fixed while translating: `scripts/convert_the_well.py` read argparse fields that no longer existed.
- 7 new tests in `tests/test_compat_es.py` (190 in total).

## v0.10.4 (3 December 2026): the Bayesian memory as a system inside Twin
Author's decision: the paper is reoriented to the Bayesian memory layer; the EHO becomes just another base predictor.
- `eho/bayes_system.py`: `BayesCertificate` (LTT with the posterior uncertainty as signal; option `bayes+ensemble` that adds the disagreement between agents) and `BayesSentinel` (per-patient conformal p-value of the standardized surprise under the posterior predictive). Both are bound to the fingerprint of the agents and the memory.
- `Twin.fit_bayesian_memory(fields=None)`: field memory by default if the domain has fields. `predict_bayes` returns fields, their SD, the spread across agents and `accepted`.
- `Twin.calibrate_bayes`, `calibrate_bayes_sentinel`, `monitor_bayes`. They are saved in both formats (including the safe one, without pickle).
- `experiments/exp_twin_bayes.py` (10 agents by default, `EHO_AGENTS`, `EHO_THREADS`) and a `twin_bayes` entry in the grid.
- Composite rule sentinel + certificate: `ContextSentinel` (surprise of the k context measurements among themselves, leave-one-out; scalars and fields) and `calibrate_bayes(composite=True)`; the LTT threshold is certified with the composite decision. `experiments/exp_composite_rule.py` and pilot (seeds 100-102) in `RESULTS.md`.
- `configs/preregistration.yaml`: tolerances proposed with a single criterion (0.25 × population SD, with a measurement floor), test population 60/20/20 and calibration sizes. Still unconfirmed.
- Signal `bayes+context` (and `bayes+ensemble+context`): predictive variance inflated by the context surprise (Birge ratio); `predict_bayes` returns the inflated SD and `context_surprise`. Second pilot with failure AUROC in `RESULTS.md`.
- Command line: `memory` (Bayesian memory, certificate and sentinel), `monitor` (state of each patient), `predict --bayes`; `train --deployment` (the option was advertised but did not exist); errors are shown in one line instead of a traceback (`EHO_DEBUG=1` for the details). End-to-end test in `tests/test_cli.py`.
- Documentation: README rewritten (what it is, what it is for, how to use it); `docs/THEORY.md` with the math of the whole system; this full history since v0.1.
- Selectable base predictor: `model.predictor: eho | fno | deeponet | transolver | mlp_per_point` (and `model.predictor_kwargs`). `Twin.train` builds the ensemble with operators from `eho/operators.py` (seed and bootstrap per agent); Bayesian memory, certificate, sentinel, LTT colony and safe saving work the same. `propose` and `incorporate` remain EHO-only and say so with a clear error. `EHO_PREDICTOR` in `experiments/exp_composite_rule.py`; pilot with FNO in `RESULTS.md`.
- 14 new tests (183 in total).
- Checked: the false-alarm rate of the two sentinels is α on average over calibrations (300 random splits: 0.099-0.103 with α = 0.1), but with 120 patients a single calibration can give 0.05-0.16. The experiment calibrates with 300.

## v0.10.3 (2 December 2026): Bayesian field memory on any predictor
See the v0.10.3 section of `RESULTS.md`.
- `BayesianFieldMemory`, `fit_bayes_field_memory`, `predict_bayes_fields`: fields enter as observation and as prediction, with the same latent state and closed-form posterior; tempered field likelihood (learned τ).
- `representations()` in all operators and `tokens` in `EHOCentral.representations`: the memory can be built on any predictor that exposes features.
- `experiments/exp_system_over_predictor.py` and a `system` entry in the grid; table in `analysis/stats.py`.
- 10 new tests (169 in total).
- Not yet integrated into `Twin` (`predict_bayes` is still scalar-only and on EHO agents).

## v0.10.2 (2 December 2026): operator baselines, core ablation and statistics
See the v0.10.2 section of `RESULTS.md`.
- `eho/operators.py`: FNO, DeepONet, Transolver and per-point MLP with the EHO interface; `fit_operator`, `create_operator`.
- Selectable core: `EHOCentral(core=...)` and `model.core: hopfield | attention | shared_attention | none`; preserved on saving and loading.
- `Domain.regular_mesh` (true in advdiff1d, burgers1d and pdebench1d): FNO requires it.
- `experiments/exp_baselines.py` (nine models, k = 0, 2 and 5) and a `baselines` entry in the grid.
- `analysis/stats.py`: tables for baselines, Bayesian memory, abstention, collective prediction and efficiency; the non-inferiority test is applied with the preregistered margin. Fixed: the summary aborted with old stopping runs.
- 14 new tests (159 in total).

## v0.10.1 (2 December 2026): own audit of v0.10.0
See `docs/archive/AUDIT_v0.10.md`.
- `RESULTS.md` recovered: it had been truncated in every version since v0.9.5 (bug in the script that updated it).
- Measured gain: the held-out cases are chosen at random and count from the round in which they arrive.
- `predict_bayes` validates patient and samples like `predict`; the Bayesian memory is saved with the model.
- `eho/provenance.py`: every result saves version, commit, preregistration and environment; `EHO_DEFINITIVE=1` requires a confirmed preregistration and a clean git tree.
- `experiments/grid.py`: covers 8 experiments, writes to one folder per campaign (`runs/v<version>/`), blood with cosine, `--definitive`, and warns about failed jobs. `analysis/stats.py --dir`.

## v0.10.0 (27 November 2026): Bayesian memory, measurement design, measured gain, preregistration
See `docs/archive/v0.10_BAYESIAN_MEMORY_AND_PREREGISTRATION.md`.
- `eho/bayes_memory.py`: low-rank Bayesian memory with closed-form posterior; `Twin.fit_bayesian_memory`, `predict_bayes`.
- `Twin.design_measurements`: what to measure on a patient (target-oriented, D-optimal), with cost.
- `active.gain: measured`: the stopping rule uses the risk before and after on a held-out reference.
- `configs/preregistration.yaml` and `eho/preregistration.py`; `colony.absolute_tolerance`.
- `experiments/exp_bayes_memory.py`; strategy `colmena_medida` in `exp_budget.py`.

## v0.9.7 (27 November 2026): fourth external audit
See `docs/archive/EXTERNAL_AUDIT_v0.9.6.md`.
- A single certified decision function (`_certify`) and a single inspection function (`context_inspection`).
- Certificate described, bound to the model fingerprint and with joint δ; query and context from the same patient.
- Split audit including incorporated data; budget reserved before simulating; costs validated; run identifiers; metadata kept separate.
- Network: convergence of H, flow and viscosity; positive viscosity; non-negative dissipation; shear units.
- `non_inferiority` with real pairing and t interval; pickle disabled by default; file integrity fingerprint.
- Sentinel: three states and threshold at equal false-alarm rate. Hopfield: `armijo` mode. LTT grid with fallback.

## v0.9.6 (27 November 2026): bugs that persisted
See `docs/archive/PENDING_v0.9.6.md`.
- Safe deployment format (without pickle); `load(allow_pickle=False)`.
- One LTT certificate per context protocol (`colony.protocols`); LTT grid informed by the reference.
- Unique identifier and manifest per simulation; the same simulation cannot be incorporated twice.
- Network: disconnected components. Hopfield: `energy_trace`. Sentinel: CUSUM. Statistics: non-inferiority.
- `exp_abstention.py` with risk-coverage frontier.

## v0.9.5 (27 November 2026): third external audit and own audit
See `docs/archive/EXTERNAL_AUDIT_v0.9.4.md`.
- Network: boundary nodes with flow pass-through, `valid` with all physical checks, gradient of the parent vessel, coupled local shear.
- Sentinel: SHA-256 fingerprint of the full state and of the protocol.
- Data: order-invariant and per-sample fingerprints; mandatory provenance audit; loading without pickle.
- LTT bound to the context protocol; single-patient context.
- Budget in conditions, runs and cost; `incorporate()` transactional and with set validation.
- Deployment without validation data; command line fixed (broken in v0.9.4).
- `experiments/exp_abstention.py`: comparison of abstention signals with the same certification.

## v0.9.4 (27 November 2026): second external audit
See `docs/archive/EXTERNAL_AUDIT_v0.9.3.md`. 21 confirmed findings; 18 fixed, 3 partial. 97 tests.
- Colony: the calibrated predictor always returned the mean; now `colony.prediction` (mean | weighted | winner). The mean stays the default because the winner gives +5 % error.
- LTT: without a certificate everything is rejected; `ltt_threshold` requires a grid; the old branch is `heuristic_threshold`.
- Stale calibration: nothing is marked as accepted; it is invalidated before modifying the models.
- Deterministic inference: the support no longer depends on the order of the queries.
- Persistence: `save(mode="resume" | "deployment")`; the resumed campaign is identical to the continuous one.
- Global budget in all modes; `mvt` requires `use_error`; run count per simulator.
- Sentinel: s0 with a separate reference, fixed probing protocol, agent fingerprint.
- Network: independent propagated flow, constitutive residual, `valid` flag, validations, correct gradients.
- `evaluate_collective()`; architectures relative to the configuration; freezable ecology; missing keys; separate data and seed fingerprints.

## v0.9.3 (27 November 2026): response to the external audit
See `docs/archive/EXTERNAL_AUDIT_v0.9.2.md`. 13 confirmed findings; 11 fixed and 2 with a partial fix.
83 tests (12 new in `tests/test_v093.py`).
- Stopping rule: stops at zero gain; invariant to batch order; inputs validated.
- Abstention: recalibration after `incorporate()`; LTT with mandatory independent calibration and predefined grid.
- Sentinel: the sequential guarantee is withdrawn; the marginal per-patient guarantee remains.
- Twin: `budget=0` respected and global cap; campaign state in the file; fields with the weights of the scalar decision.
- Microvascular network: conservative and bounded phase separation; convergence indicators; realistic tolerance.
- Ecology: evolution set separate from validation.
- `load_flexible`: no silent discards.

## v0.9.2 (26 November): per-patient alarm and stopping rule in blood
- Sentinel: conformal p-value PER PATIENT (mean surprise against calibration patients), with guarantee P(alarm | known) ≤ α. The per-sample martingale remains as a score without a guarantee.
- Stopping rule tested in blood.

## v0.9.1 (26 November): blood with cosine decay
- The blood runs are repeated with a cosine-decay learning rate (`training.rate: cosine`).

## v0.9 (26 November): efficiency audit
- `compact()`: −72 % parameters without losing accuracy. Sentinel in a single pass per agent.
- Calibrated stopping rule (90th percentile of the error on known cases), arbiter between three predictors, learning curves (`exp_efficiency.py`, `exp_stability.py`).

## v0.8.1 (25 November): what could be solved without the cluster
- Fixes and short CPU experiments prior to the long runs.

## v0.8 (26 November): biological mechanisms with a mathematical model
- `foraging.py`: stopping rule from the marginal value theorem with a giving-up time.
- `sentinel.py`: ACh/NE normalized surprise, conformal martingale and active probing.
- `mixture.py`: fast-slow arbiter. Ecological succession and Chesson diagnostic.

## v0.7 (26 November): audit for *Nature Computational Science*
- The plasmodial memory stores the context-free position of each node (novelty compared different spaces) and is rebuilt with the final encoder.
- Novelty by Kirchhoff effective resistance (`model.novelty: resistance`).
- Abstention with a finite-sample guarantee: `colony.calibration: ltt` (Learn-then-Test).
- `model.ecology: false` (ablation); `baselines.py` with 9 novelty detectors, 5 strategies for what to simulate, and tuned fine-tuning.
- 1D Burgers domain with pseudospectral solver (validated against Cole-Hopf, error 1e-8); Pries law as a third blood model; PDEBench 1D reader; domain from file; The Well converter (not tested with a real file).
- Paper experiments (`exp_novelty.py`, `exp_budget.py`, `exp_few_shot.py`), 10-seed grid and `analysis/stats.py`.

## v0.6 (25 November): model factory
- Declarative configuration (`eho/config.py`, `configs/*.yaml`), domain registry, new-domain template.
- `Twin`: build, train, calibrate, predict, propose, incorporate, save and load. Command line `python -m eho`.
- The colony also decides when to stop proposing simulations.

## v0.5 (25 November): more robust colony, less forgetting and polycythemia
- More stable colony, continual learning with less forgetting; population with polycythemia (visible shift).

## v0.4 (25 November): what to simulate next
- `NoveltyValue` (`eho/active.py`): absolute value in [0, 1] per agent; `colony_select(..., normalize=False)` chooses or abstains if nothing is worth it.

## v0.3 (25 November): per-episode memory and calibrated colony
- Memory indexed by episode; `ColonyPredictor` calibrates the quorum for a target coverage using site inspection as confidence; diverse colonies (`eho/hive.py`: different data, simulator, architecture and memory).

## v0.2 (25 November): general framework
- Three domain-independent modules: AI core (`eho/central.py`), memory (`eho/memory/`: episodic, long-term neural, plasmodial) and colony (`eho/colony.py`).
- Domains as classes (`eho/domains/`): `Blood` and `AdvectionDiffusion1D`.

## v0.1 (24 November): EcoHopfield Operator for blood
- Physical slicing, Hopfield core with energy, Lotka-Volterra ecology of experts, thermodynamic closure, microvascular network with Pries law, inverse inference by flow matching, blood panel, active learning, synthetic data and LAMMPS/DPD reader.
- Four decisions that changed relative to the design document, based on evidence:
  1. Monotone flow curve instead of a convex network (the convex network gave absurd initial viscosities); ψ = ∫τ is still convex.
  2. Each expert's niche by affinity only, abundance only in the mixture (otherwise, competitive exclusion).
  3. Centered representations for the niche (without centering a single species survived).
  4. The memory correction is written at the end of training, not during it (it was storing stale keys).
