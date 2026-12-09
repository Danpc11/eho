# Experiments

Scripts used by the paper (see `REPRODUCE.md` for the commands and the figures each feeds):

| Script | Paper |
|---|---|
| `exp_system_over_predictor.py` | H1 (Fig. 2, Extended Data Table 1, Extended Data Fig. 1), confirmatory |
| `exp_composite_rule.py` | H2 and H3 (Figs. 3 and 4, Extended Data Table 2), confirmatory; FNO bases, exploratory |
| `exp_twin_bayes.py` | Sentinel comparison (Fig. 4b, Extended Data Table 3), confirmatory |
| `exp_sentinel_fields.py` | State-based sentinel, exploratory |
| `exp_failure_rule.py` | Which event is certified (Extended Data Fig. 2), exploratory |
| `exp_example_patient.py` | Fig. 1, exploratory |
| `exp_real_cgmacros.py`, `exp_cgmacros_naive.py` | CGMacros (Fig. 5, Extended Data Fig. 3), exploratory |
| `exp_novelty.py` | Shared set-up (`SETUP`, `build_sets`) imported by the scripts above |
| `grid.py` | Launches the confirmatory grid (`--definitive`) |

The other scripts (`exp_ablation`, `exp_abstention`, `exp_active*`, `exp_baselines`, `exp_bayes_memory`,
`exp_budget`, `exp_central_fewshot`, `exp_collective_prediction`, `exp_colony`, `exp_continual`, `exp_ecology`,
`exp_efficiency`, `exp_few_shot`, `exp_inverse_network`, `exp_stability`) belong to earlier versions of the project
(v0.1-v0.10). They still run and their results are in the older sections of `RESULTS.md`, but the paper does not
use them.
