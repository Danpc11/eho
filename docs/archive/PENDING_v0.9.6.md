# Bugs that persisted after v0.9.5: what was fixed in v0.9.6 and what remains

Date: 27 November 2026. New tests: `tests/test_v096.py` (8).

| # | Persisting bug | Status in v0.9.6 | Test |
|---|---|---|---|
| 1 | The model file was a pickle | **Fixed for deployment.** Safe format (`eho/persistence.py`): only tensors, numbers and JSON; read with `weights_only=True`. Predicts exactly the same (difference 0.0), also after `compact()`. `Twin.load(path, allow_pickle=False)` rejects any pickle. The checkpoint for resuming is still a pickle (it carries data and campaign objects): for own use only | `test_safe_deployment_roundtrip` |
| 2 | A single certified threshold per model | **Fixed.** `colony.protocols: [0, 1, 2, 5]` calibrates one certificate per number of measurements; at prediction time the matching one is used, and with an uncalibrated protocol nothing is certified | `test_certificate_per_context_protocol` |
| 2b | The LTT sequence stopped at a single early failure and certified nothing (own finding: in blood it certified with risk 0.2 and not with 0.3) | **Fixed.** The threshold grid is chosen with the reference data (independent of the calibration): few thresholds, between half and all of the coverage that the reference suggests is achievable | `test_informed_ltt_grid_is_valid_and_more_powerful` |
| 3 | Data identity only by content; repeated simulations were counted twice | **Partly fixed.** Each incorporated simulation has an identifier and an entry in `Twin.registry` (round, simulators, cost and whatever `manifest` fields are passed). Incorporating the same one twice raises an error. The domains still need to generate the manifest from the real simulator | `test_unique_simulation_ids_and_manifest` |
| 4 | Cost was not measured | **Partly.** The seconds of each fit and the declared cost per simulation are recorded. The simulator's GPU hours must be supplied by whoever runs it (`incorporate(cost=...)`) | same test |
| 5 | The network did not detect disconnected components | **Fixed.** Error if a component has no node with pressure | `test_disconnected_network_rejected` |
| 6 | Hopfield energy: no bound for the discrete step | **Measured, not proven.** `EHOCentral.energy_trace()` gives the energy at each step. On 480 samples per domain (Burgers, blood, advection-diffusion), with the untrained and the trained model: 0 % of steps with increasing energy. This is empirical evidence; the theoretical bound is still pending | `test_energy_trace_reports_discrete_violations` |
| 7 | No non-inferiority tests or classical sentinel baselines | **Tools ready.** `analysis/stats.non_inferiority()` (margin fixed in advance; requires ≥ 5 seeds) and `Sentinel.cusum()`, included in `exp_novelty.py`. The runs are missing | `test_non_inferiority`, `test_cusum_baseline` |
| 8 | `RESULTS.md` referred to a reading that had not been written | **Fixed** (v0.9.6 section of `RESULTS.md`) | — |

## What is still pending

- **Requires the cluster:** 10 seeds, regenerating all results prior to v0.9.4, non-inferiority tests
  with a fixed margin, CUSUM/GLR versus the sentinel, real DPD data.
- **Requires modeling work:** using the coupled local shear in `exp_inverse_network.py` with physical
  units and without `no_grad`; phase separation at boundary nodes (currently "well mixed", a hypothesis);
  theoretical bound for the discrete Hopfield step; stability of the coupled system with ecology.
- **Requires a decision from you:** license and `CITATION.cff`; whether the colony becomes just an ablation.
- **Format:** the checkpoint for resuming is still a pickle.
