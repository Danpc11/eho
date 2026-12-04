# eho

**Personalized digital twins from a few measurements, that know when not to trust themselves.**

Repository: https://github.com/Danpc11/eho · Version 0.11.1 (3 December 2026)

> **Status.** Everything has been tested only on synthetic data, with 1 to 10 seeds and with the preregistration
> unconfirmed: **no result is citable yet.** What is missing and in what order: `docs/AUDIT_v0.10.md`.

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

The motivating case is **hemorheology**: predicting how a patient's blood flows (apparent viscosity in
vessels of different diameters, cell-free layer) from a few laboratory measurements, when the mechanics
of their red blood cells (stiffness, aggregation) cannot be measured directly and changes with disease
(healthy, prediabetes, type 2 diabetes).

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
python -m eho new-domain glucose     # creates my_domains/glucose.py and configs/glucose.yaml
```

A domain is a class with `generate(n_episodes, per_episode, regime, seed)`. With existing data (DPD,
HemoCell, measurements) it is enough to save them as a dictionary of tensors and point to them in the
configuration (`training_data`, `validation_data`, `calibration_data`).

## What the data show so far

Synthetic, 10 agents, 10 seeds per domain (`RESULTS.md`, v0.10.4):

| | Blood | Burgers | Advection-diffusion |
|---|---|---|---|
| Scalar error with 2 measurements: base → colony → **memory with fields** | 1.00 → 0.72 → **0.15** | 1.83 → 0.87 → **0.67** | 1.53 → 0.76 → **0.71** |
| Certified coverage on known patients: colony → memory | 0.12 → **0.97** | 0.05 → **0.42** | 0 → 0.03 |
| Hidden-shift detection (α = 0.1): sentinel v0.8 → Bayesian | 0.40 → **0.98** | 0.50 → 0.60 | **1.00** → 0.81 |

- The memory with observed fields is the best prediction on known patients in all three domains.
- Its certificate is valid and covers much more than the colony's; out of distribution it does not
  protect, and that is what the composite rule is for: in blood it lowers the risk of a mixed population
  from 0.07 to 0.01 (pilot).
- In the PDE domains almost nothing can be certified with the proposed tolerance. With FNO as the base
  predictor (`model.predictor: fno`), Burgers drops from 36 % to 15-17 % failures and, choosing each agent's
  epoch on its out-of-bag episodes (`training.epoch_selection: oob`), certifies in 5 of 10 seeds (7.5 % failures
  among the accepted patients). Advection-diffusion does not improve with FNO or Transolver; its first output
  (tol 0.044) is the one that breaks under a shift.

## Reproducing the experiments

```bash
PYTHONPATH=. python3 experiments/exp_twin_bayes.py blood 0         # one run (≈17 min with 4 threads)
PYTHONPATH=. python3 experiments/exp_composite_rule.py blood 100   # composite rule (pilot seeds)
EHO_PREDICTOR=fno EHO_EPOCH_SELECTION=oob PYTHONPATH=. python3 experiments/exp_composite_rule.py burgers1d 0 40
python3 experiments/grid.py --gpus 0,1,2,3 --threads 4 --experiments twin_bayes --seeds 0-9
python3 analysis/stats.py --dir runs/v0.10.4
```

- Useful variables: `EHO_AGENTS` (agents in the ensemble, 10 by default), `EHO_THREADS` (CPU threads per
  run), `EHO_RESULTS` (output folder), `EHO_DEVICE`.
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
| Domains (blood, Burgers, advection-diffusion, PDEBench, from file) | `eho/domains/` |
| Configuration, preregistration, provenance, safe saving | `eho/config.py`, `eho/preregistration.py`, `eho/provenance.py`, `eho/persistence.py` |
| Active learning and stopping rule | `eho/active.py`, `eho/foraging.py` |
| Microvascular network, thermodynamics, blood panel, inverse inference | `eho/network.py`, `eho/thermo.py`, `eho/panel.py`, `eho/inference.py` |
| Command line | `eho/__main__.py` |
| Experiments, grid, statistics | `experiments/`, `analysis/stats.py` |

## Limitations

- **Synthetic data only.** No real data yet (DPD simulations, published tables, PhysioNet).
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
| `docs/THEORY.md` | The math of the system and what is proven, measured or open |
| `CHANGELOG.md` | What changed in each version, since v0.1 |
| `RESULTS.md` | All results tables, from the most recent to the oldest |
| `docs/AUDIT_v0.10.md` | What is missing, by priority, and which author decisions remain open |
| `docs/EXTERNAL_AUDIT_*.md` | External audits and their responses |
| `configs/preregistration.yaml` | Preregistered analysis (unconfirmed) |

License and how to cite: pending (author's decision).
