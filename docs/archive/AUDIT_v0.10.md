# Audit of v0.10.0: what is missing (2 December 2026)

Audit environment: fresh installation (Python 3.13, PyTorch 2.15, CPU, 2 threads), from the delivered
v0.10.0 zip. The 139 tests of v0.10.0 also pass in this environment. Responding
version: v0.10.1 (145 tests; 6 new in `tests/test_v0101.py`).

## 1. Defects found and fixed in v0.10.1

| # | Defect | How it was checked | Fix |
|---|---|---|---|
| 1 | **`RESULTS.md` had lost its entire history.** The script that appended each version truncated the file before reading it. Since v0.9.5 each zip only contained the section for its own version (48, 69, 34 and 67 lines, versus 1,005 in v0.9.4) | Comparing the file across the seven delivered zips | Rebuilt without loss from the zips (1,223 lines, from v0.1 to v0.10). A test checks that all versions are present |
| 2 | **Measured gain: the cases held out as reference were always those with the highest identifier.** In `exp_budget.py` the new cases have the highest identifiers: the rule withheld exactly the new cases from learning | Execution: from a batch 0-7 it always held out 6 and 7 | They are chosen at random with a seed |
| 3 | **Measured gain: the first round did not see what was new.** The initial reference was only the validation (known regimes); what was held out entered for the following round | Reading the code and execution | What is held out enters the reference before measuring: "before" and "after" are evaluated on the same cases, including those of the round |
| 4 | `predict_bayes` accepted measurements from another patient and samples repeated between query and context (`predict` has rejected them since v0.9.7) | Execution | A single shared validation |
| 5 | The Bayesian memory was not saved: after `save` and `load` it had to be refitted | Execution, in both formats | It is saved in the checkpoint and in the safe deployment file; it predicts the same after loading |
| 6 | **The preregistration prevented nothing**: only one experiment saved its fingerprint, and the grid did not even consult it | Search in the code | `EHO_DEFINITIVE=1` and `grid.py --definitive` require a confirmed preregistration and a repository with no uncommitted changes |
| 7 | **The cluster grid covered 3 of the 8 current experiments**, did not run the exhausted pool, trained blood with a constant rate and did not warn if a job failed | Reading | Covers 8 experiments, blood with cosine, and exits with an error if something failed |
| 8 | **The grid skipped seeds.** It skips jobs that already have a JSON, and `results/` ships with results from earlier versions (seeds 0-2): on the cluster it would have mixed old and new results | Reading | Each campaign writes to its own folder (`runs/v<version>/`); `stats.py --dir` |
| 9 | The results did not say which code produced them | Inspection of the JSON files | `eho/provenance.py`: version, commit, preregistration, PyTorch, device and date in each JSON |

## 2. Method finding that was NOT fixed: the preregistered tolerances

With the tolerances I proposed in `configs/preregistration.yaml`, the number of failing predictions was measured
(seed 0, 60 patients from known regimes and from an intermediate one):

| Domain | Proposed tolerance | Failing predictions | What happens to the certificate (risk 0.1, 90 calibration patients) |
|---|---|---|---|
| Blood | 10 % in viscosity; 0.05 in the cell-free layer | **0.8 %** | Certified accepting 100 %: there is nothing to abstain from |
| Burgers | 0.50 and 0.50 | 10.3 % | **Nothing is certified**, not even with risk 0.2 (the signal chosen with the reference was the classifier) |
| Advection-diffusion | 0.25 and 0.25 | not measured | The run was cut off by the time limit |

- **In blood almost nothing fails**: with a 10 % tolerance in viscosity the certificate is obtained by accepting
  everything. The abstention is left with nothing to do and the experiment proves nothing.
- The cause is twofold: the tolerance is loose and the test population does not include out-of-distribution
  patients. Both things must be decided (and preregistered): a clinically meaningful tolerance, and a
  test population with a shift (polycythemia; Pries law) in a declared proportion.
- **In Burgers there is not enough power**: with 90 calibration patients a risk of 0.1 cannot be certified
  when 10 % of the predictions fail (it takes 22 accepted in a row without failure, or several hundred
  patients if there are failures). The calibration size was not in the preregistration and it has to be.
- That is why the preregistration remains at `confirmed: false`. A `to_decide` block was added to the file with
  these three things: blood tolerance, test population and calibration patients.

## 3. Stopping rule after the fix (Burgers, pool exhausted in round 2, seed 0)

Ensemble error on what is new as a function of the simulations used:

| Simulations | 4 | 8 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|
| Greedy value (never stops) | 0.741 | 0.602 | 0.518 | 0.549 | 0.468 | 0.644 |
| Colony with measured gain (v0.10.1) | 0.842 | 0.651 | 0.572 | 0.604 | 0.520 | 0.621 |

- **With the corrected reference, the rule no longer stops: it spent all 24 simulations.** In v0.10.0 it stopped
  at 12, "just when the new cases ran out". That result was produced by defects 2 and 3
  (biased reference, blind in the first round), not by the rule. It is withdrawn.
- The underlying cause: the risk after refitting oscillates between rounds (0.47 to 0.64 with the same rules) more
  than the gain one wants to measure is worth. A round "wins" or "loses" because of refitting noise.
- The greedy curve is not monotone either: with 24 simulations the error is worse than with 12. Continuing
  to incorporate known cases worsens what is new (forgetting). That is a continual-learning problem,
  not a stopping-rule problem, and it has to be measured separately.
- What would be needed: estimating the refitting noise (repeating it with several seeds or by resampling the
  reference) and counting a round as useful only if the gain exceeds it; and a reference larger than 1 or
  2 cases per round. The surprise rule (v0.9) is still the only one with evidence of savings, from 2
  seeds per domain.
- One seed, one domain.

## 4. Status of the five claims in the paper plan

| Claim in the plan (25 November) | What the data say today (synthetic, 1-3 seeds) | Status |
|---|---|---|
| 1. With 2-5 measurements, memory matches fine-tuning | The three-part memory ties with fine-tuning in blood only with cosine decay. The Bayesian memory (v0.10) reduces the error more, but it has not been compared with fine-tuning under the same protocol | Open; the comparison is missing |
| 2. Plasmodial memory detects what is new better than classical uncertainty | False: a kNN or Mahalanobis in the same space match it. What does work is the sentinel for hidden shifts (AUROC 0.93 in Burgers, 0.80 in blood, with low power in blood) | Reformulate: the sentinel, not plasmodial memory |
| 3. The colony reaches the error of random selection with half the simulations and knows when to stop | The colony chooses the same as the greedy rule. The stopping rule saves a third or a half when the pool runs out (1-2 seeds per domain) | Reformulate: the stopping rule, not the colony |
| 4. The colony rejects out-of-distribution inputs with high coverage | The bee dynamics improves neither prediction nor abstention compared with the mean and the spread across agents. The certificate works, but see section 2 | Reformulate: ensemble with certified abstention |
| 5. The same core works in another real domain | Only our own synthetic domains (Burgers, advection-diffusion). No external data | No evidence |

The thesis and title of the plan ("Brainless memory and collective decisions…") no longer correspond to what
the data support. The plan, the figures and the abstract have to be rewritten.

## 5. What is missing, by priority

**Blocks submission (without this there is no paper):**
1. **Real data.** There are none: Mirheo not installed and without sweep scripts; the PDEBench reader
   and the The Well converter were never tested with a real file; the published viscosity tables
   have not been extracted; MIMIC not started.
2. **Operator baselines.** FNO, DeepONet and Transolver are not implemented; neither are MAML nor MC
   dropout. The ablation of the Hopfield core versus conventional attention is missing, as is the table of eight
   models the reviewer asked for.
3. **Statistics.** No experiment goes beyond 3 seeds. `non_inferiority()` exists but no analysis
   calls it. `stats.py` does not summarize abstention, Bayesian memory, collective prediction or efficiency.
4. **Citable results: none yet.** Everything prior to v0.9.4 is invalidated (agent metric
   instead of ensemble, shared seeds, calibrations corrected afterwards) and everything after has
   1-2 seeds. Everything has to be regenerated with the grid.

**Needed to support the claims:**
5. Bayesian memory versus tuned fine-tuning and the arbiter, same protocol. Integrate it into the certificate
   and the sentinel (today it is a separate predictor), and extend it to fields (it only predicts scalars).
6. Target-oriented simulation acquisition and multifidelity: not implemented. Today the system decides what
   to measure on a patient, not which simulation to run.
7. The reviewer's seven stopping scenarios (intermittent novelty, noise, heterogeneous costs…): only
   the exhausting pool has been tested.
8. Power of the sentinel in blood (alarm in 23 % of the shifts), versus CUSUM at an equal
   false-alarm rate: tools ready, runs not done.
9. Microvascular network: SI units, local shear in `exp_inverse_network.py`, end-to-end gradient.

**To publish the repository:**
10. License and `CITATION.cff` (author's decision); continuous integration; pinned environment file;
    README rewritten (today it describes the colony as the predictor and accumulates version notes) and in English.
11. The 2 GPU tests have never been run: everything was developed on CPU.
12. The checkpoint for resuming is still a pickle; clinical privacy is not validated.

## 6. What is solid

- Suite of 145 tests reproducible in an environment different from the development one.
- Statistical contracts of the abstention (independent calibration, protocol, model fingerprint).
- Microvascular network with a complete physical contract.
- Safe deployment format. Quickstart and command line working.

## 7. Update for v0.10.2 (same day)

- **Item 2 (baselines), partly addressed.** FNO, DeepONet, Transolver and a per-point MLP are in
  `eho/operators.py`, and the ablation of the Hopfield core in `EHOCentral(core=...)`. MAML, MC
  dropout and the official codes with their hyperparameters are missing.
- **Item 3 (statistics), partly addressed.** `stats.py` now summarizes all the experiments of the
  grid and applies the non-inferiority test with the preregistered margin. The seeds are still missing.
- **Result (3 seeds, synthetic; `RESULTS.md`):** the EHO does not win on accuracy. FNO is far
  superior on fields over a mesh; fine-tuning of DeepONet and Transolver wins on blood scalars with
  k = 5; the Hopfield core cannot be distinguished from conventional attention. The memory does not adapt the fields.
- **Consequence for the paper plan:** a claim of accuracy versus neural operators
  does not hold. What is defensible is the system around the predictor: gradient-free adaptation, certified
  abstention, sentinel and stopping rule. Those components do not depend on the core and could be mounted
  on top of an FNO or a Transolver; this should be tested before deciding the thesis.
- **New work that follows from this:** (a) make the memory also adapt the fields; (b) test the Bayesian memory
  and the abstention on top of an FNO and a Transolver as base predictor; (c) decide whether the
  Hopfield core is kept for its energy property or replaced.

## 8. Update for v0.10.3 (same day)

- Items (a) and (b) of section 7 done: the memory adapts the fields and it was tested on FNO,
  Transolver and DeepONet. Result in `RESULTS.md`: the Bayesian memory does not depend on the predictor and
  improves on each one's own adaptation (scalars: 42 of 42 paired comparisons; fields: 13 of 14
  predictor-domain pairs; the exception is FNO fine-tuning in advection-diffusion).
- **Thesis the data support today:** a low-rank Bayesian memory layer that personalizes
  any neural operator with 2 to 5 measurements, without gradients and with uncertainty. The Hopfield
  core and the ecology of experts are not necessary for that result.
- **Item (c), author's decision:** keep the EHO as one of the base predictors (and the Hopfield
  core for its energy property) or reorient the paper to the memory layer.
- **Missing:** integrating the field memory into `Twin` (certificate, sentinel, saving); testing it with
  an ensemble; fine-tuning with a larger grid; abstention with a population that has failures (tolerances and
  out-of-distribution patients, still to be decided); 10 seeds; real data.

## 9. Update for v0.10.4 (3 December 2026)

- **Author's decision (item c of section 7): the paper is reoriented to the Bayesian memory
  layer.** The EHO remains as one more base predictor.
- Done what was missing from section 8: the field memory is integrated into `Twin` with its own LTT
  certificate, its own sentinel and saving in both formats (`eho/bayes_system.py`), and tested on the
  ensemble (10 agents) with 10 seeds per domain. Results in `RESULTS.md`, section v0.10.4.
- What the (synthetic) data support: the memory with observed fields is the best prediction on what is
  known; its certificate is valid on what is known and covers much more than the colony's; its sentinel
  is far superior in blood and worse than the v0.8 one under visible shifts in the PDE domains.
- Checked that the false-alarm rate of the sentinels is α on average over calibrations;
  with a single calibration of 120 patients it can end up between 0.05 and 0.16 (calibration now uses 300).
- Environment with CUDA (`requirements-cuda.txt`); the 2 GPU tests pass for the first time (178 in total in
  that environment). On GPU these experiments are slower than on CPU.

**Still blocking:**
1. Tolerance, risk and test population of the preregistration (`to_decide`). With the current tolerance,
   in blood nothing fails (trivial abstention) and in advection-diffusion 23 % fail (nothing is certified).
2. Composite rule sentinel + certificate, calibrated as a whole: it is the only thing that would protect out of
   distribution.
3. Real data. Local candidates (PhysioNet data use agreement, do not version): GE-75, cerebral perfusion
   in diabetes (≈ 90 subjects, blood pressure and cerebral blood flow per maneuver), and MIMIC-IV 3.1 as covariates
   (hematocrit, fibrinogen, HbA1c).
4. Comparison with fine-tuning under the same protocol (claim 1 of the plan), now with 10 seeds.

**Item 10 (publishing the repository), progress on 3 December:** README rewritten (what it is, what it is
for, usage and status; no accumulated version notes), complete `CHANGELOG.md` since v0.1,
`docs/THEORY.md`, pinned environment (`requirements-cuda.txt`) and command line reviewed end to end
(`tests/test_cli.py`). Still pending: license and `CITATION.cff` (author's decision), continuous
integration and an English version of the README.
