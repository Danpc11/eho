"""Provenance of each result (v0.10.1): with which code, environment and preregistration it was produced.

Each experiment saves this block in its JSON. With the environment variable EHO_DEFINITIVE=1 (set by
`experiments/grid.py --definitive`) the experiment refuses to run if the preregistration is not
confirmed or if the repository has uncommitted changes: a definitive result must be reproducible
from a commit.
"""
import datetime
import os
import platform
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def provenance() -> dict:
    from . import __version__
    from .preregistration import load
    try:
        pre = load()
        pre = {"fingerprint": pre["fingerprint"], "confirmed": bool(pre.get("confirmed", False))}
    except Exception as e:                                   # no preregistration file
        pre = {"fingerprint": None, "confirmed": False, "error": str(e)}
    commit, dirty = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain", "--untracked-files=no"))
    # v0.12.3: an untracked source file (new module or script) also makes the run not reproducible from the commit
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "eho", "experiments", "analysis", "scripts")
    dirty = dirty or any(f.endswith(".py") for f in (untracked or "").splitlines())
    definitive = os.environ.get("EHO_DEFINITIVE") == "1"
    if definitive:
        if not pre["confirmed"]:
            raise RuntimeError("Definitive run without a confirmed preregistration: review configs/preregistration.yaml "
                               "and set `confirmed: true`.")
        if commit is None or dirty:
            raise RuntimeError("Definitive run with uncommitted changes in git (or outside a repository): "
                               "commit first, so that the result is tied to a commit.")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"version": __version__, "commit": commit, "unconfirmed_changes": dirty, "definitive": definitive,
            "preregistration": pre, "torch": torch.__version__, "python": platform.python_version(),
            "device": os.environ.get("EHO_DEVICE", "auto"), "gpu": gpu, "cpu_threads": torch.get_num_threads(),
            "environment": {k: v for k, v in os.environ.items() if k.startswith("EHO_")},
            "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}


def results_dir() -> str:
    """Folder where the experiments write (EHO_RESULTS; default results/). The grid uses one folder
    per campaign: that way the results of earlier versions that come in results/ do not mix with the
    new ones or make the grid skip seeds."""
    d = os.environ.get("EHO_RESULTS", "results")
    Path(d).mkdir(parents=True, exist_ok=True)
    return d
