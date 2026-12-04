# Response to the external audit of v0.9.2

Date: 27 November 2026. Responding version: v0.9.3. Each item states whether it was confirmed in the
code, what was changed and which test covers it (`tests/test_v093.py`).

## Bugs and vulnerabilities (section 3 of the audit)

| # | Finding | Verdict | Change in v0.9.3 | Test |
|---|---|---|---|---|
| 3.1 | The stopping rule does not stop with zero gain | **Confirmed** | Strict inequality; the giving-up time is evaluated first; `reference`, `tau`, `beta` and the finiteness of the gains are validated | `test_stop_zero_gain`, `test_stop_validates_inputs` |
| 3.2 | The marginal gain depends on the order within the batch | **Confirmed** | The moving average is updated once per round with the mean gain | `test_stop_batch_permutation` |
| 3.3 | The sentinel's sequential guarantee is not justified | **Confirmed** (already seen: 0-12.5 % false alarms in blood) | The claim is withdrawn. The martingale remains as a score without a guarantee; the only guarantee is the per-patient alarm (marginal, under exchangeability) | `test_alarma_por_paciente_respeta_alfa` |
| 3.4 | `incorporate()` does not recalibrate the abstention | **Confirmed** | Automatic recalibration after each incorporation (`active.recalibrate`), with new calibration patients if they are generated; `calibration_current` is reported in `predict()` | `test_resume_campaign_and_recalibrate` |
| 3.5 | Fields = simple mean; scalars = collective decision | **Confirmed** | Fields are combined with weights according to each agent's closeness to the scalar decision; uniform under abstention. **Pending:** integral field-scalar constraint and a calibration of the fields themselves | `test_field_weights_follow_scalar_decision` |
| 3.6 | Saving and loading loses the campaign state | **Confirmed** | `stopping`, simulations used and calibration currency are saved | `test_resume_campaign_and_recalibrate` |
| 3.7 | `torch.load(weights_only=False)`; privacy of `include_data=False` | **Confirmed**, partial fix | Explicit security and privacy warnings in `save`/`load`. **Pending:** `state_dict`/safetensors + JSON format and separating the validation from the deployable file | — |
| 3.8 | `budget=0` was replaced by the default | **Confirmed** | `None` → default; negative → error; 0 → empty list; `total_budget` is never exceeded | `test_zero_and_total_budget` |
| 3.9 | LTT: thresholds ordered with the calibration itself; `calib` optional | **Confirmed** | `calib` mandatory (error if missing); threshold grid fixed with the other set (`ltt_grid`); explicit abstention if nothing is certified; Monte Carlo check | `test_ltt_requires_independent_calibration`, `test_ltt_no_certified_threshold_abstains`, `test_ltt_grid_controls_risk` |
| 3.10 | H was clipped without correcting the red-cell flux | **Confirmed** | The phase-separation fraction is constrained so that no branch exceeds H_max; H = Q_rbc/Q with no later clipping | `test_rbc_flux_consistency_and_bound` |
| 3.11 | Degenerate cases and missing convergence indicators | **Confirmed**, and worse than described | Source without H, branches without flow and unresolved edges are handled and reported; `solve` returns `converged`, `iterations`, `final_H_change`, `rbc_identity`, `unresolved`. Own finding: with the fixed tolerance of 1e-10 the 4-level tree NEVER converged (it stalls at ~1e-7) and was returned without warning; now `tol=1e-6`, 100 iterations | `test_zero_flow_and_convergence_flags` |
| 3.12 | The validation decides which experts survive | **Confirmed** | Separate evolution set (`fit_central(evo=...)`, `Twin.evolution_data`, `domain.evolution_data`). With file data lacking an evolution set, the validation is used and this is documented | (covered by the Twin tests) |
| 3.13 | `load_flexible` silently discards weights | **Confirmed** | Only variable-size memory buffers are omitted; any other incompatibility raises an error; the omitted keys are reported | `test_flexible_load_equivalence_and_strictness` |

## Mathematical robustness (section 4)

- **4.1 Discrete Hopfield.** Agreed: the decreasing-energy test covers the continuous dynamics and
  test cases, not a bound for the discrete step. Pending: backtracking step search or a stability
  bound, and reporting the distribution of violations.
- **4.2 Lyapunov of the ecology.** Agreed: it holds with r and A frozen. It must not be presented as
  stability of the coupled system. Consistent with the Chesson diagnosis of v0.8.1 (0 pairs coexist).
- **4.3 Thermodynamic consistency.** Agreed: "physics-informed" for the viscosity closure
  and the network; not "thermodynamically consistent operator" for the full system.
- **4.4 Foraging.** Agreed: the gain is the error BEFORE learning, not the measured improvement. No
  optimality is claimed. Pending: acquisition by expected risk reduction per unit cost.

## Results (section 5) and originality (section 6)

Agreed on everything. It was already written in `RESULTS.md`: the sentinel's power in blood is low
(23 %), two or three seeds are not enough, the simulation savings demonstrate the stopping rule and not
collective selection, and the triple arbiter does not improve on the fast-slow one. Added to pending:
non-inferiority tests, power curves versus the number of measurements, CUSUM/GLR as baselines and the seven
stopping scenarios. They require the cluster.

## Repository (section 9)

- The versions are tagged in Git (v0.9.2 onward).
- Pending items that depend on a decision by the author: `LICENSE` and `CITATION.cff`.
- Technical pending items: continuous integration, `environment.lock.yml`, `REPRODUCIBILITY.md` and linking each
  result to commit, configuration, seeds and hardware.
