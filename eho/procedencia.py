"""Procedencia de cada resultado (v0.10.1): con qué código, entorno y prerregistro se produjo.

Cada experimento guarda este bloque en su JSON. Con la variable de entorno EHO_DEFINITIVO=1 (la pone
`experiments/rejilla.py --definitivo`) el experimento se niega a correr si el prerregistro no está
confirmado o si el repositorio tiene cambios sin confirmar: un resultado definitivo debe poder
reproducirse a partir de un commit.
"""
import datetime
import os
import platform
import subprocess
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parent.parent


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def procedencia() -> dict:
    from . import __version__
    from .preregistro import cargar
    try:
        pre = cargar()
        pre = {"huella": pre["huella"], "confirmado": bool(pre.get("confirmado", False))}
    except Exception as e:                                   # sin archivo de prerregistro
        pre = {"huella": None, "confirmado": False, "error": str(e)}
    commit, sucio = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain", "--untracked-files=no"))
    definitivo = os.environ.get("EHO_DEFINITIVO") == "1"
    if definitivo:
        if not pre["confirmado"]:
            raise RuntimeError("Corrida definitiva sin prerregistro confirmado: revise configs/preregistro.yaml "
                               "y ponga `confirmado: true`.")
        if commit is None or sucio:
            raise RuntimeError("Corrida definitiva con cambios sin confirmar en git (o fuera de un repositorio): "
                               "haga commit antes, para que el resultado quede ligado a un commit.")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"version": __version__, "commit": commit, "cambios_sin_confirmar": sucio, "definitivo": definitivo,
            "preregistro": pre, "torch": torch.__version__, "python": platform.python_version(),
            "dispositivo": os.environ.get("EHO_DEVICE", "auto"), "gpu": gpu, "hilos_cpu": torch.get_num_threads(),
            "entorno": {k: v for k, v in os.environ.items() if k.startswith("EHO_")},
            "fecha_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}


def directorio_resultados() -> str:
    """Carpeta donde los experimentos escriben (EHO_RESULTADOS; por defecto results/). La rejilla usa una
    carpeta por campaña: así los resultados de versiones anteriores que vienen en results/ no se mezclan
    con los nuevos ni hacen que la rejilla se salte semillas."""
    d = os.environ.get("EHO_RESULTADOS", "results")
    Path(d).mkdir(parents=True, exist_ok=True)
    return d
