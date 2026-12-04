# Response to the second external audit (of v0.9.3)

Date: 27 November 2026. Responding version: v0.9.4. Tests: `tests/test_v094.py` (14 new).

## Prediction and statistical guarantees

| # | Finding | Verdict | Change in v0.9.4 | Test |
|---|---|---|---|---|
| 3.1 | The calibrated predictor always returned the mean of the agents | **Confirmed.** This is the most important finding: it explains why "the colony does not beat an average" since v0.3 (it was an average) | The winner of the dynamics is separated from the quorum. `colony.prediction`: `mean`, `weighted` or `winner`, the same in calibration and inference. Comparison of the three in `RESULTS.md` | `test_calibrated_colony_selects_winner` |
| 3.2 | Without a certified threshold, a high future support was accepted | **Confirmed** | Threshold = ∞ and an explicit state: the predictor rejects everything if LTT did not certify | `test_uncertified_ltt_rejects_unseen_support` |
| 3.3 | The LTT branch with thresholds from the calibration itself remained | **Confirmed** | `ltt_threshold` requires a grid; the old branch is `heuristic_threshold`, documented as having no guarantee | same test |
| 3.4 | Acceptance happened with a stale calibration | **Confirmed** | With a non-current calibration nothing is marked as accepted; the invalidation happens before the models are modified | `test_stale_calibration_rejects` |
| 3.5 | The support depended on the order of the queries | **Confirmed** | `BeeColony.decide` uses a new generator per call | `test_query_order_invariance` |

## Continual learning and persistence

| # | Finding | Verdict | Change | Test |
|---|---|---|---|---|
| 5.1 | Saving and loading changed future learning | **Confirmed** | Two formats: `save(mode="resume")` (data, what was incorporated, evolution, campaign) and `"deployment"`; a deployment model refuses `incorporate()`. `incorporate` fixes its seed, so the resumed campaign is identical to the continuous one | `test_resume_training_equivalence` |
| 5.2 | The global budget could be exceeded | **Confirmed** | Cap in all modes, also for the scouts; `incorporate()` fails if it is exceeded (`strict_budget`). **Pending:** unique simulation identifiers | `test_budget_all_modes` |
| 5.3 | `use_error: false` with `stopping: mvt` | **Confirmed** | The combination is rejected with a clear error | `test_budget_all_modes` |
| 5.4 | The number of simulations is not the real cost | **Confirmed**, partial fix | Physical conditions and runs per simulator are counted. **Pending:** CPU/GPU hours | `test_resume_training_equivalence` |

## Sentinel

| # | Finding | Verdict | Change | Test |
|---|---|---|---|---|
| 6.1 | s0 was estimated with the calibration patients | **Confirmed** | s0 is fixed with a separate reference set (or a third of the calibration) before calibrating | `test_conformal_fixed_score_and_protocol` |
| 6.2 | The probing protocol must match | **Confirmed** | `fit(probe=...)` fixes the protocol and `patient_pvalues` applies the same one | same test |
| 6.3 | The sentinel did not detect changes in the agents | **Confirmed** | Fingerprint of the agents; if they change, recalibration is required | same test |

## Microvascular network

| # | Finding | Verdict | Change | Test |
|---|---|---|---|---|
| 7.2 | `rbc_identity` was an identity by construction | **Confirmed** | The propagated flux is returned and compared with H·Q | `test_network_residuals_and_validation` |
| 7.3 | Final H and Q could come from different fixed points | **Confirmed** | `constitutive_residual` and a `valid` flag (converged, nothing unresolved, small residual) | same test |
| 7.4 | Degenerate cases | **Confirmed**, partial fix | Protected division with more than two outlets; diameters, lengths, inlet hematocrit and pressure conditions are validated. **Pending:** detecting disconnected components | same test |
| 7.5 | Bounds detached from the graph | **Confirmed** | Bounds as tensors; the gradient matches finite differences with the constraint active | `test_network_phase_gradient` |

## Training and evaluation

| # | Finding | Verdict | Change | Test |
|---|---|---|---|---|
| 8.1 | `evaluate()` averages individual errors | **Confirmed** | `evaluate_collective()` gives the MAE of the agents, of the ensemble, of the colony, of what is accepted, coverage and selective risk; `exp_budget.py` reports both | `test_evaluate_collective_prediction` |
| 8.2 | The default architectures overrode the configuration | **Confirmed** | Diversity is an offset relative to `model.d` and `model.n_slices`; with the default base it gives the same as before | `test_config_architecture_respected` |
| 8.3 | Without extinctions, the ecology kept changing | **Confirmed** | `active.ecology_in_finetune: false` freezes abundances; when incorporating, the evolution set is used and not the validation | `test_frozen_ecology` |
| 8.4 | `load_flexible` did not check for missing keys | **Confirmed** | Error if a parameter that is not variable-size memory is missing | `test_missing_checkpoint_parameter` |
| 8.5 | Seeds shared between training and the held-out pool | **Confirmed**: with seed 0 they coincided | Held-out and test seeds in separate ranges; fingerprint check (`assert_disjoint`) inside `exp_budget.py` | `test_seed_dataset_overlap` |

## Consequence for earlier results

- Every error reported with `Twin.evaluate()` (the budget and stopping experiments) is the average
  of the agents' errors, not that of the collective predictor.
- With seed 0, the held-out pool of `exp_budget.py` shared seeds with the training.
- The active probing results did not use the same protocol in calibration and in use.
These results must be regenerated before being cited.

## Agreed, no code change yet

Sections 9 to 12: non-inferiority test with a margin fixed in advance, CUSUM and GLR as baselines,
ablations at equal budget, more seeds, independent DPD data and the global objective function as a
theoretical direction. Also the recommendation not to add more mechanisms and to consolidate three contributions:
adaptation through memory, limits of knowledge and budget management.
