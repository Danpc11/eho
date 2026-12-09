# Response to the fourth external audit (of v0.9.6)

Date: 27 November 2026. Responding version: v0.9.7. New tests: `tests/test_v097.py` (15).
Goal of this version: have the method and code bugs fixed BEFORE launching on the cluster.

## Code and method bugs

| # | Finding | Verdict | Change in v0.9.7 | Test |
|---|---|---|---|---|
| 3.1 | `evaluate_collective()` used the default certificate, not the one for the context | **Confirmed** | A single certified decision function, `Twin._certify()`, shared by `predict()` and `evaluate_collective()`; evaluating with a k without calibration raises an error | `test_evaluar_uses_certificate_of_its_protocol` |
| 3.2 | With 5 measurements, the inspection in deployment was not the one used in calibration | **Confirmed** | A single inspection function, `hive.context_inspection()` (leave-one-out with all the others), used in calibration, evaluation and deployment | `test_same_inspection_in_calibration_and_deployment` (k = 5) |
| 3.3 | The number of measurements does not define the protocol | **Confirmed**, partial fix | `predict()` requires query and context from the same episode and with no shared samples. The certificate is described (`protocol["certificate"]`: context selection, statistical unit, error, tolerance, risk, δ, distribution) and bound to the SHA-256 fingerprint of the model: if the agents change, nothing is certified. Whether the measurements really belong to that patient cannot be checked by the code | `test_context_must_belong_to_query_patient`, `test_certificate_is_bound_to_model_and_described` |
| 3.4 | The audit ignored what had been incorporated and used the previous validation | **Confirmed** | Audits initial training + everything incorporated, and the validation that is passed | `test_audit_covers_incorporated_data_and_current_validation` |
| 3.5 | Individual certificates versus a joint guarantee | **Agreed** | `colony.joint_guarantee` (default): δ is split among protocols. Successive recalibrations are counted (`issued`) and the certificate's note gives the joint bound; there is no automatic α spending across recalibrations | same test |
| 4.1 | The manifest could overwrite the identifier | **Confirmed** | User metadata goes in `metadata` | `test_manifest_cannot_override_and_costs_validated` |
| 4.2 | Identity only by data fingerprint | **Confirmed** | `incorporate(ids=[...])`: run identifier given by whoever runs the simulator; the fingerprint remains as a second check (the same data with a different id are rejected) | same test |
| 4.3 | Negative, non-finite or missing costs | **Confirmed** | Finite, non-negative cost; mandatory if there is a cost budget | same test |
| 4.4 | The budget was checked after simulating | **Confirmed** | `reserve()` / `release()`: the reservation is deducted from the budget before running; `incorporate()` consumes it. Flow: propose → reserve → simulate → incorporate | `test_reserve_before_running` |
| 5.1 | With coupled shear only the convergence of H was checked | **Confirmed** (10.8 % error in the flow) | Joint convergence of H, flow and viscosity; `flow_residual` and a `consistent_flow` check in `valid`; the flow used for the shear is damped | `test_shear_coupled_convergence_checks_flow` |
| 5.2 | Shear units undefined | **Confirmed**, partial fix | Internal units documented and `shear_scale` (= 1 / μ_plasma) to obtain s⁻¹. **Pending:** the whole solver in SI | — |
| 6 | `non_inferiority` accepted unpaired vectors | **Confirmed** | Per-seed dictionaries or vectors of equal length; finite values; positive margin. Paired t interval by default (the percentile bootstrap under-covers with few seeds). The text no longer says it demonstrates equivalence | `test_non_inferiority_requires_real_pairs` |
| 7.1 | Loading with pickle was enabled by default | **Confirmed** | `allow_pickle=False` by default; on the command line, `--allow-pickle` | `test_pickle_disabled_by_default` |
| 7.2 | Safe loading is not privacy | **Agreed** | Documented: the memories and the registry may derive from patient data; clinical privacy is not validated | — |
| 7.3 | The certificate was not bound to the file | **Confirmed** | Integrity fingerprint in the file; on loading it is recomputed and, if it does not match, an error is raised. Detects corruption, not forgery (that would need a digital signature) | `test_export_integrity_hash` |
| 8.4 | Statistical unit of the risk | **Agreed** | The certificate declares its unit (one query per patient). `exp_abstention.py` additionally reports mean risk per patient and patients with any failure, uncertified | — |
| 8.5 | Multiple comparisons across signals and risks | **Agreed** | The signal is chosen only with the reference (`signal_chosen_on_reference`) and frozen; the others are a comparison | — |
| 8.6 | The LTT grid returned empty if the reference suggested nothing | **Confirmed** | Falls back to the blind grid instead of abstaining; the margin is a parameter. The sentence "it is only a limit of the data" is withdrawn: power, calibration size and the search also matter | `test_ltt_grid_falls_back_instead_of_abstaining` |
| 9.1 | The sentinel mixed missing data with anomalous data | **Confirmed** | Patients without valid measurements are excluded from the calibration; three states: compatible, out of distribution, insufficient evidence | `test_sentinel_insufficient_evidence_and_equal_false_alarm` |
| 9.2 | CUSUM must be compared at an equal false-alarm rate | **Agreed** | `Sentinel.threshold_at_false_alarm()`; the docstring requires an ordering that makes physical sense | same test |
| 10 | The energy test did not check that the energy decreased | **Confirmed** | `armijo` mode in the core (per-sample backtracking search): E_{t+1} ≤ E_t by construction. The test checks descent; with an absurd step (α = 20) the fixed step violates it in ~25 % of the steps and Armijo in 0 % | `test_armijo_guarantees_energy_descent` |
| 11 | Negative viscosity accepted and marked valid | **Confirmed** | Non-positive or non-finite viscosity: error. `valid` additionally requires dissipation Σ Q ΔP ≥ 0 | `test_negative_viscosity_rejected_and_dissipation_reported` |

Own bug found while fixing: when unifying the inspection, `predict_with_inspection` lost its
`no_grad` and left tensors with a graph in the predictor (copying the Twin failed). Fixed before packaging.

## Decision on the mechanisms (in agreement with the reviewer's table)

| Component | Status in the code |
|---|---|
| Physics-informed operator, Hopfield core, episodic memory, long-term memory, ensemble | Kept |
| Colony for predicting | Removed as the default since v0.9.4 (`colony.prediction: mean`); remains as an option |
| Colony for abstaining | Experimental comparison (`exp_abstention.py`); it is not the best signal |
| Colony for acquiring, stopping rule, sentinel, LTT | Kept; pending validation with 10 seeds |
| Ecology, plasmodial memory | Kept as ablations (`model.ecology`, `model.memory`) |

## Proposed mathematical development: what was adopted and what remains as a roadmap

Already adopted: guaranteed discrete energy descent (Armijo, their Proposition 1 in practice); physical
contract of the network (positive viscosity, non-negative dissipation, complete residuals); certificates with
a statistical unit and joint δ; minimum calibration size m_min = ⌈log δ / log(1 − r)⌉ (already in `ltt_grid`).

Roadmap (these are new functions, not fixes; they should be decided before freezing the architecture):
1. Low-rank Bayesian memory (Kalman-type update of the patient's latent state, with Σ_k ⪯ Σ_{k−1}).
2. Acquisition aimed at a physical target, Δ_G(x) / C(x), and multifidelity (which simulator to use).
3. Stopping rule with measured gain (risk before and after on an independent reference).
4. Constitutive potential with a shear-independent context (their Proposition 4) and viscosity derived from the same potential.
5. Network as a variational problem and sensitivities by implicit differentiation or adjoint.
6. Centered projection P in the Hopfield step and a step bound; stability of the coupled system.

## Before launching on the cluster

- [x] A single certified inference function and a single inspection function.
- [x] Split audit including what was incorporated; seeds in separate ranges.
- [x] Certificates described, bound to the model and with joint δ.
- [x] Budget with prior reservation, validated costs and run identifiers.
- [x] Network with full convergence and physical contract.
- [x] Non-inferiority test with real pairing.
- [ ] Fix in advance: non-inferiority margin, risk and tolerance per domain, and the abstention signal.
- [ ] Decide whether roadmap items 1-3 go in before the 10 seeds (it would change the results).
