#!/usr/bin/env bash
# Installs the EHO environment on the server (Ubuntu, 4 × RTX A4000) and checks it.
# Usage:  bash scripts/install_server.sh        (from the repository root)
set -euo pipefail

ENV=hemotwin
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^${ENV} "; then
  conda create -y -n "$ENV" python=3.12
fi
conda activate "$ENV"

# PyTorch from PyPI for Linux x86_64 bundles CUDA; the system CUDA is not needed.
pip install --upgrade pip
pip install torch numpy scipy pytest duckdb pandas pyarrow matplotlib

echo "=== PyTorch and GPU ==="
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB")
PY

echo "=== MPI (for HemoCell/LAMMPS) ==="
which mpirun mpicc 2>/dev/null || echo "MPI not installed (it can be installed with: conda install -c conda-forge openmpi)"

echo "=== Tests (CPU and GPU) ==="
EHO_DEVICE=cuda:0 python -m pytest -q tests

echo "=== Speed comparison CPU vs GPU ==="
python scripts/speed_diagnostic.py

echo "Done. Activate the environment with: conda activate $ENV"
