# eho

**Personalized digital twins from a few measurements, that know when not to trust themselves.**

Repository: https://github.com/Danpc11/eho · Version 0.12.3 (8 December 2026)

> **Status.** The preregistered hypotheses (seeds 1000-1009) were tested in four simulated domains and are
> reported with exploratory analyses on real CGM data (CGMacros) in the manuscript in `paper/`; every number is
> in `RESULTS.md`, and `REPRODUCE.md` maps each figure and table to its command. Research software: no clinical
> use.

> **Names.** Code, API, CLI, config keys and files are now in English. The old Spanish names keep working as
> aliases, so old configs, saved models and CLI commands still work.

## What it is

A PyTorch system that takes a learned physical model (a *neural operator* trained on simulations of many
patients) and adds three capabilities:

1. **Personalize from a few measurements.** With 2 to 5 measurements of a new patient, a *low-rank
   Bayesian memory* infers what distinguishes that patient and corrects the predictions of scalars
   (e.g. apparent viscosity) and of fields (full profiles), with their uncertainty. It retrains nothing:
   it is a closed-form formula that takes milliseconds.
2. **Abstain with a guarantee.** A statistical *certificate* (Learn-then-Test) decides which predictions
   to accept so that, among the accepted ones, the fraction that fails the tolerance does not exceed a
   fixed risk (e.g. 10 %), with probability ≥ 1 − δ.
3. **Warn when the patient does not resemble anything known.** A *sentinel* gives a p-value per patient
   with controlled false alarms. Combined with the certificate (composite rule), it rejects
   out-of-distribution patients, which is exactly where the guarantee does not apply.

It works on top of **any base predictor** that exposes its internal features: the EcoHopfield Operator
(EHO) the project started with, FNO, DeepONet, Transolver, or an ensemble of them.

## What it is for

The main clinical case (v0.12) is the **glucose response to meals in type 2 diabetes**: predicting a
patient's glucose 2 h after a meal, the 0-2 h incremental area and the whole continuous-glucose-monitoring
curve, from two of their earlier meals, when their physiology (insulin sensitivity, beta-cell response,
gastric emptying) cannot be measured directly. Simulator: the Dalla Man 2007 meal model (`glucose` domain);
real patients: CGMacros (PhysioNet). The second physiological case is **hemorheology** (apparent viscosity
and cell-free layer, `blood` domain); two PDEs (Burgers, advection-diffusion) test generality.

It applies equally to any problem with this shape:

- many **episodes** (patients, fluids, materials), each with **hidden** parameters;
- a simulator or a set of simulations to learn the general physics;
- **few measurements** of the case of interest, and the need to know **when the prediction is reliable**.

It also includes a model factory (declarative configuration and command line), continual learning
(`incorporate`), deciding what to simulate or measure next, and a rule for when to stop simulating.

## How it works

```
conditions x ──► base predictor (ensemble) ──► μ(x), features h(x)
                                                    │
patient measurements (k = 2-5) ──► Bayesian memory: posterior N(m_k, Σ_k) of the latent state z_p
                                                    │
                                    prediction ŷ(x*) = μ(x*) + J(x*) m_k  ± SD
                                                    │
                   context sentinel ──► alarm? ──► yes: abstain
                                                    │ no
                   LTT certificate ──► confidence ≥ certified threshold? ──► accept / abstain
```

The full math, and what is proven versus only measured: **`docs/THEORY.md`**.

## Installation

```bash
git clone https://github.com/Danpc11/eho.git && cd eho
pip install -r requirements.txt            # torch, numpy, scipy, pyyaml, pytest (h5py only for PDEBench/The Well)
PYTHONPATH=. python3 -m pytest -q tests    # ~10 min on CPU; 2 tests only run with a GPU
```

With a GPU: a separate environment with `requirements-cuda.txt` (torch with CUDA 13.0; see the file header).
`EHO_DEVICE` selects the device (`cpu`, `cuda:0`, …; by default the GPU if there is one). With the current
models and synthetic data the CPU is faster than an RTX A4000: the batches are too small.

## Usage

### Command line

```bash
python -m eho domains                                     # available domains
python -m eho config-example blood -o configs/my.yaml     # configuration with all default values
python -m eho train configs/my.yaml -o models/m.eho       # trains the ensemble and calibrates it

# Bayesian memory + certificate (composite rule) + sentinel; --deployment: file that is safe to share
python -m eho memory models/m.eho --allow-pickle -o models/m_bm.eho --deployment

python -m eho predict models/m_bm.eho query.pt --context measurements.pt --bayes   # prediction + accepted
python -m eho monitor models/m_bm.eho patients.pt                                  # compatible / out of distribution
python -m eho info    models/m_bm.eho

python -m eho propose     models/m.eho candidates.pt --budget 4 --allow-pickle     # what to simulate (or nothing)
python -m eho incorporate models/m.eho simulated.pt -o models/m2.eho --allow-pickle # learn without forgetting
```

The `.pt` files are dictionaries of tensors in the format of `eho/domains/base.py`. `train` saves a
checkpoint to keep learning (pickle format: only your own files, hence `--allow-pickle`); `--deployment`
saves a safe file, without training data, that can only predict.

### From Python

```python
from eho import Twin

g = Twin.from_config("configs/blood.yaml").train()
g.fit_bayesian_memory()                                        # memory for scalars and fields
g.calibrate_bayes(signal="bayes+context", composite=True)      # LTT certificate with the sentinel gate
g.calibrate_bayes_sentinel()                                   # per-patient sentinel

r = g.predict_bayes(query, context)        # context: 2-5 measurements of the SAME patient
r["scalars"], r["std"], r["fields"], r["accepted"], r["p_context_sentinel"]
g.monitor_bayes(patients)["states"]        # "compatible" | "out_of_distribution" | "insufficient_evidence"
g.design_measurements(candidates, target, n=2)   # what to measure on the patient to reduce the uncertainty
g.save("models/m.eho", mode="deployment")
```

The `states` values are still returned in Spanish: `"out_of_distribution"` = out of distribution,
`"insufficient_evidence"` = insufficient evidence.

### A domain of your own

```bash
python -m eho new-domain my_disease  # creates my_domains/my_disease.py and configs/my_disease.yaml
```

A domain is a class with `generate(n_episodes, per_episode, regime, seed)`. With existing data (DPD,
HemoCell, measurements) it is enough to save them as a dictionary of tensors and point to them in the
configuration (`training_data`, `validation_data`, `calibration_data`).

## What the data show so far

**Confirmatory** (preregistered hypotheses and tolerances, seeds 1000-1009, `RESULTS.md`, v0.12):

| | Glucose | Blood | Burgers | Advection-diffusion |
|---|---|---|---|---|
| H1: memory with 2 measurements vs tuned fine-tuning (5 base predictors) | better in 4/5 | better or non-inferior in 4/4 | better in 5/5 | better in 5/5 |
| H2: certified coverage on known patients, memory vs colony v0.9 (risk ≤ 0.10) | **0.84** vs 0.24 | **0.93** vs 0.13 | 0 vs 0 | 0 vs 0 |
| H3: risk among accepted in a shifted population, certificate alone → composite rule | 0.15 → **0.03** | 0.10 → **0.01** | nothing accepted | nothing accepted |
| H3: hidden-shift detection (α = 0.1), sentinel v0.8 → Bayesian | 0.34 → 0.32 | 0.36 → **0.99** | 0.44 → 0.53 | **1.00** → 0.83 |

- The memory adapts at least as well as the predictor's own adaptation in 18 of 19 predictor-domain pairs
  (preregistered test). Part of the glucose advantage comes from seeds on which the neural-operator base failed
  to train; without them, 17 of 19 (glucose with FNO and Transolver no longer meet the margin).
- Its certificate holds and covers far more patients than ensemble-vote abstention in the two physiological
  domains. In the PDEs the base fails on 35 % of patients and nothing can be certified. With FNO and out-of-bag
  epoch selection, Burgers was certified in 4 of 20 exploratory seeds, with 7 failures among 74 accepted.
- Out of distribution, the composite rule is what protects. The context sentinel catches visible shifts and the
  hidden shift of blood, but only a third of the hidden shift of glucose and about half of the PDE shifts.
- **Real patients** (CGMacros, 45 adults, exploratory): with two meals the memory predicts the 2-h glucose with
  1.67 mmol/L of error, against 2.02 for the population mean, 1.92 for the patient's own mean, 2.14 for the
  last meal, 1.86 for a per-patient offset and 2.35 for fine-tuning. Over participants, it beats the patient's
  own mean by 0.23 mmol/L (95 % CI 0.05-0.41). Its 95 % interval covers 92-93 % of meals. There are not enough
  participants to calibrate a certificate.

## Reproducing the experiments

`REPRODUCE.md` gives the command behind every figure and table of the paper. Quick checks:

```bash
pytest -q                                          # 216 tests, about 10 min on CPU
python3 paper/figures.py 1 2 3 4 5 ed1 ed2 ed3     # redraws every figure from results/ in about a minute
PYTHONPATH=. python3 experiments/exp_composite_rule.py blood 100   # one composite-rule run (pilot seed)
```

- Useful variables: `EHO_AGENTS` (agents in the ensemble, 10 by default), `EHO_THREADS` (CPU threads per
  run), `EHO_RESULTS` (output folder), `EHO_DEVICE`, `EHO_CGMACROS` (prepared real data, outside the repository).
- **Preregistration** (`configs/preregistration.yaml`): seeds, risk, tolerances and comparisons are fixed
  before the definitive runs. `grid.py --definitive` requires it to be confirmed and the repository to
  have no uncommitted changes; every result saves the version, commit and preregistration fingerprint.

## Structure

| Component | File |
|---|---|
| Twin: train, calibrate, predict, memory, monitor, propose, incorporate, save | `eho/twin.py` |
| Bayesian memory (scalars and fields), measurement design | `eho/bayes_memory.py` |
| Certificate, sentinel and composite rule for the memory | `eho/bayes_system.py` |
| Learn-then-Test, colony | `eho/colony.py` |
| Sentinel v0.8, agent fingerprint | `eho/sentinel.py` |
| Base predictors: EHO (slicing, Hopfield, ecology) and FNO, DeepONet, Transolver, MLP | `eho/central.py`, `eho/hopfield.py`, `eho/ecology.py`, `eho/operators.py` |
| Domains (glucose, blood, Burgers, advection-diffusion, PDEBench, from file) | `eho/domains/` |
| Configuration, preregistration, provenance, safe saving | `eho/config.py`, `eho/preregistration.py`, `eho/provenance.py`, `eho/persistence.py` |
| Active learning and stopping rule | `eho/active.py`, `eho/foraging.py` |
| Microvascular network, thermodynamics, blood panel, inverse inference | `eho/network.py`, `eho/thermo.py`, `eho/panel.py`, `eho/inference.py` |
| Command line | `eho/__main__.py` |
| Experiments, grid, statistics | `experiments/`, `analysis/stats.py` |

## Limitations

- **Real data are few.** 45 participants (CGMacros) show adaptation and calibrated uncertainty, but are too few
  to calibrate a certificate or to show out-of-distribution detection; the speed of real meals is approximated
  from their composition. Everything else is simulated.
- The memory is linear-Gaussian on learned features: its uncertainty is optimistic out of distribution
  (hence the sentinel and the composite rule).
- The abstention guarantee holds only for patients like those used for calibration, with the calibrated protocol.
- The colony's bee dynamics and the plasmodial memory do not improve on their simple baselines; the
  Hopfield core does not improve accuracy compared with conventional attention.
- Saving to keep learning uses pickle: only your own files. There is no clinical privacy guarantee for
  models trained on patient data.

## Documentation

| File | Contents |
|---|---|
| `docs/PAPER.md` | The story of the paper: objective, hypotheses, evidence and structure |
| `docs/THEORY.md` | The math of the system and what is proven, measured or open |
| `CHANGELOG.md` | What changed in each version, since v0.1 |
| `RESULTS.md` | All results tables, from the most recent to the oldest |
| `REPRODUCE.md` | The command behind every figure and table of the paper |
| `docs/archive/` | Earlier audits, their responses and internal reviews of the manuscript (history only) |
| `configs/preregistration.yaml` | Preregistered analysis (confirmed 4 December 2026; glucose addendum in `configs/preregistration_glucose.yaml`) |

## License and how to cite

Free for academic research, teaching and other noncommercial use under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md); commercial use is not permitted without a separate
licence from the authors. The CGMacros data used in the real-patient analysis are not part of this repository
and keep their own PhysioNet licence (CC BY-NC-SA 4.0).

Cite with `CITATION.cff` (Pérez-Calixto D., Tovar H., INMEGEN) and the paper draft in `paper/`.
