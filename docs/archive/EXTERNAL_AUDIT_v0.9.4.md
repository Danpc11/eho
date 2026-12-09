# Response to the third external audit (of v0.9.4) and own audit

Date: 27 November 2026. Responding version: v0.9.5. New tests: `tests/test_v095.py` (12).

## Reviewer's findings

| # | Finding | Verdict | Change in v0.9.5 | Test |
|---|---|---|---|---|
| 3.1 | Impossible hematocrit (H ≈ 4000) marked as valid at boundary nodes with through-flow | **Confirmed** | Nodes with imposed pressure and both inlet and outlet edges exchange blood with the exterior: if blood enters, it brings `H_in[node]` (without it, the network is left unresolved); if it leaves, the extraction is well mixed. `valid` additionally requires finite variables, H in [0, H_max], conservation of volume and of cells, identity and constitutive consistency; `checks` is returned | `test_boundary_node_with_throughflow`, `test_valid_flag_requires_physical_range` |
| 3.2 | The sentinel's fingerprint collides when weights are permuted and does not see buffers | **Confirmed** | SHA-256 of the full `state_dict` (name, shape, dtype, content) plus the protocol (k, probe, α) | `test_fingerprint_changes_on_permutation_and_buffers` |
| 3.3 | The episode hash depends on the order of the samples | **Confirmed** | Order-invariant fingerprint and an additional per-sample check (detects the same patient with fewer observations). **Pending:** persistent patient and simulation identifiers | `test_episode_hash_order_invariant_and_partial_overlap` |
| 3.4 | The LTT certificate was not bound to the context protocol | **Confirmed** | The calibration protocol is saved; with a different number of measurements the prediction is returned but not certified (`protocol_matches`); a context with several patients raises an error. **Pending:** separate thresholds for k = 0, 1, 2, 5 | `test_ltt_certificate_bound_to_context_protocol` |
| 3.5 | Data independence depended on the user | **Confirmed** | `audit_splits()` is mandatory when training and when calibrating (training, validation, evolution, calibration) | `test_provenance_audit_is_mandatory` |
| 4.1 | The budget only counted physical conditions | **Confirmed** | Three independent caps: conditions, runs (`run_budget`) and cost (`cost_budget`, with `incorporate(cost=...)`) | `test_execution_and_cost_budgets` |
| 4.2 | The correspondence between per-simulator sets was not validated | **Confirmed** | One set per agent, same episodes and same visible conditions; `zip(strict=True)`. **Pending:** per-run manifest | `test_incorporar_validates_and_is_transactional` |
| 4.3 | Continual learning was not transactional | **Confirmed** | `incorporate()` restores the full state if something fails | same test |
| 4.4 | The deployment file carried the validation | **Confirmed**, partial | Deployment no longer includes validation or data. DATA files are loaded without pickle (`weights_only=True`). **Pending:** the model file is still a pickle | `test_deployment_file_has_no_validation_data` |
| 5.2 | It had not been shown that the colony is needed to abstain | **Agreed** | New experiment `exp_abstention.py` (see `RESULTS.md`) | — |
| 5.3 | The v0.9.4 comparison used coverage, not LTT | **Agreed** | Clarified in `RESULTS.md`; the new experiment uses LTT for all | — |
| 7.1 | The inverse-network experiment did not check `valid` | **Confirmed** | Fails if the solution is not valid and saves residuals and iterations | — |
| 7.2 | The parent vessel diameter was not differentiable | **Confirmed** | No `float()` or `torch.tensor([...])`; gradient checked with finite differences | `test_parent_diameter_gradient` |
| 7.3 | Viscosity with a fixed shear of 100 s⁻¹ | **Confirmed**, partial | `solve(shear_coupled=True)` passes the local shear 32\\|Q\\|/(πD³) to the viscosity and converges with it. **Pending:** use it in `exp_inverse_network.py` with physical units and remove the `no_grad` for the end-to-end inverse problem | `test_shear_coupled_solve` |

## Own audit (bugs the reviewer did not point out)

| # | Finding | How it was found | Status |
|---|---|---|---|
| P1 | **The command line was broken in v0.9.4**: `eho train` saved a deployment file and `eho incorporate` refused to continue | Reading `__main__.py` after the format change | Fixed: it saves for resuming by default, `--deployment` to export; `test_cli_train_then_incorporate` |
| P2 | A network without internal nodes made the residual computation fail | While testing the reviewer's case | Fixed |
| P3 | Data files (.pt) were loaded with pickle unnecessarily | Search for `weights_only=False` | Fixed in 6 of 7 places; the model file remains |
| P4 | `eho evaluate` only showed the average of the agents' errors | Reading the command line | Fixed: it also shows the collective one |

Own checks that came out fine (audit script, not in the suite):
- Training twice with the same seed gives identical predictions (difference 0.0).
- Predicting in batches or one at a time gives the same scalar (1e-7) and the same support.
- Inference does not modify the memory; the query labels do not influence the prediction.
- `incorporate` works with one set per simulator and after `compact()`.
- The inspection error is computed the same way in calibration and in use when the context has k samples.

## Bugs and weaknesses that persist

1. **Insecure model format** (pickle). Requires separating weights (`state_dict`/safetensors), configuration (JSON) and calibration state. This is the most important security pending item.
2. **A single LTT threshold per model.** Outside the calibrated protocol nothing is certified; certificates per number of measurements are missing.
3. **Data identity by content, not by provenance.** A manifest is missing (patient, simulator, version, parameters, seed, cost).
4. **Cost in runs and in a figure given by the user**; GPU hours are not measured.
5. **Microvascular network:** does not detect disconnected components; phase separation at boundary nodes with through-flow is "well mixed" (a hypothesis, not a law); the coupling with local shear is not yet used in the experiment.
6. **Limited mathematical guarantees:** Hopfield energy without a bound for the discrete step; Lyapunov of the ecology only with frozen parameters; the stopping rule uses the error before learning.
7. **Statistics:** 1-3 seeds; no non-inferiority tests; no CUSUM/GLR as sentinel baselines.
8. **Everything is still synthetic**, and almost all results prior to v0.9.4 must be regenerated.

## How to improve it (suggested order)

1. Freeze the architecture: core + episodic memory + ensemble with abstention + sentinel + stopping rule. Ecology, plasmodial memory and predictive colony as ablations.
2. Secure model format and data manifest (pending items 1 and 3) before touching clinical data.
3. LTT certificates per protocol (pending item 2).
4. Regenerate results on the cluster with 10 seeds and a non-inferiority margin fixed in advance.
5. Real DPD data and the hemorheology figure with coupled local shear.
