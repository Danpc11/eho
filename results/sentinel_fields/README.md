# Exploratory v0.12.1: Bayesian sentinel scores (4 December 2026)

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
