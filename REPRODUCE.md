# Reproducing the paper

Every figure and table of `paper/main.tex` is drawn from JSON files in `results/`. This file gives, for each, the
command that wrote those files and the command that draws it. All commands run from the repository root.

## Environment

- Python 3.12, PyTorch 2.x (CPU is enough; a GPU shortens the confirmatory grid). `pip install -e ".[dev,paper]"`
  installs the package, pytest and matplotlib. `requirements-cuda.txt` pins the versions used for the paper.
- Tests: `pytest -q` (216 tests, about 10 min on CPU; two GPU tests are skipped without CUDA).
- Threads per run: `EHO_THREADS` (default: PyTorch's choice). Output folder: `EHO_RESULTS` (default `results/`).

## 1. Redraw every figure from the result files (about 1 min)

```bash
python3 paper/figures.py 1 2 3 4 5 ed1 ed2 ed3   # -> paper/fig*.pdf, paper/edfig*.pdf (and PNG previews)
cd paper && tectonic -X compile main.tex          # or pdflatex twice
```

## 2. Confirmatory runs (preregistered; seeds 1000-1009)

The preregistration (`configs/preregistration.yaml`, `configs/preregistration_glucose.yaml`) fixes seeds, risk,
tolerances and comparisons. `--definitive` refuses to start unless it is confirmed and the git tree is clean, and
takes the seeds from it. The confirmatory files were produced at commit `edda926` (v0.11.1) and moved from the
campaign folder to `results/confirmatory/`.

```bash
PYTHONPATH=. python3 experiments/grid.py --definitive --gpus 0,1,2,3 --threads 4 \
    --experiments system,twin_bayes,composite --domains glucose,blood,burgers1d,advdiff1d
python3 analysis/stats.py --dir runs/v<version>                     # H1-H3 tables
python3 analysis/stats.py --dir results/confirmatory --h1-sensitivity   # post hoc H1 sensitivity
```

Time per seed and domain on 4 CPU threads plus one GPU (from the `seconds` field of the files): `system` 3-10 min,
`composite` about 25 min, `twin_bayes` about 60 min. The full grid (120 runs) takes about a day on 4 GPUs.

| Paper item | Files | Experiment |
|---|---|---|
| Fig. 2a, Extended Data Table 1, Extended Data Fig. 1 | `results/confirmatory/system_*_s10*.json`, `h1_sensitivity.json` | `exp_system_over_predictor.py` |
| Fig. 2b | same | same |
| Fig. 3a,b, Extended Data Table 2 | `results/confirmatory/composite_*_s10*.json` | `exp_composite_rule.py` |
| Fig. 4a | same | same |
| Fig. 4b (context sentinel) | same | same |
| Fig. 4b (held-out-measurement and ensemble sentinels), Extended Data Table 3 | `results/confirmatory/twin_bayes_*_s10*.json` | `exp_twin_bayes.py` |

## 3. Exploratory runs

| Paper item | Command | Files |
|---|---|---|
| Fig. 1 | `PYTHONPATH=. python3 experiments/exp_example_patient.py 3000` | `results/example_patient_s3000.json` |
| Fig. 3c (FNO) | `EHO_PREDICTOR=fno PYTHONPATH=. python3 experiments/exp_composite_rule.py <burgers1d\|advdiff1d> <seed>`, seeds 0-9 | `results/composite_*_fno_s*.json` |
| Fig. 3c (FNO + OOB) | `EHO_PREDICTOR=fno EHO_EPOCH_SELECTION=oob ...exp_composite_rule.py <domain> <seed>`, seeds 0-9 and 2000-2009 | `results/composite_*_fno_oob_s*.json`, `results/v0.12.1/` |
| State-based sentinel (text) | `PYTHONPATH=. python3 experiments/exp_sentinel_fields.py <domain> <seed>`, seeds 2000-2009 | `results/sentinel_fields/` |
| Extended Data Fig. 2 | `EHO_THREADS=8 PYTHONPATH=. python3 experiments/exp_failure_rule.py <seed>`, seeds 3001-3015 | `results/failure_rule_s30*.json` |
| Fig. 5, Extended Data Fig. 3 | see section 4 | `results/real_cgmacros_v0123_s*.json` |

## 4. Real data (CGMacros)

CGMacros 1.0.0 is distributed by PhysioNet (https://doi.org/10.13026/3z8q-x658) under its own licence; download it
there (a PhysioNet account and acceptance of the data use terms may be required). No participant-level data, raw
or derived, are in this repository, and the scripts write derived files only outside it.

```bash
python3 scripts/prepare_cgmacros.py /path/to/CGMacros /path/outside/repo/cgmacros   # 45 adults, 941 meals
export EHO_CGMACROS=/path/outside/repo/cgmacros
for s in $(seq 0 9); do EHO_THREADS=2 PYTHONPATH=. python3 experiments/exp_real_cgmacros.py $s; done   # ~10 min each
PYTHONPATH=. python3 experiments/exp_cgmacros_naive.py                               # model-free baselines
```

`exp_real_cgmacros.py` writes aggregate results to `results/real_cgmacros_v0123_s<seed>.json` and per-participant
errors to `runs/cgmacros_participants/` (ignored by git; needed only for the pooled comparison over participants).

## Provenance

Every result file has a `provenance` block: package version, git commit, whether the tree had uncommitted changes,
the preregistration hash, PyTorch and Python versions, device and threads, and the date. RESULTS.md lists every
number in the paper with the files it comes from.
