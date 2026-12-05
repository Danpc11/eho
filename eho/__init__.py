"""EcoHopfield Operator (EHO)."""
import os
import torch


def default_device() -> torch.device:
    """EHO_DEVICE=cpu|cuda|cuda:1 ; default cuda if there is a GPU."""
    name = os.environ.get("EHO_DEVICE")
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


__version__ = "0.12.1"

from ._compat import copy_old_env as _copy_old_env
_copy_old_env()                     # EHO_HILOS, EHO_AGENTES, ... (names up to v0.10.4)


def __getattr__(name):
    # lazy import: `from eho import Twin, Config` without import cycles
    if name == "Twin":
        from .twin import Twin
        return Twin
    if name == "Config":
        from .config import Config
        return Config
    from ._compat import ES2EN                 # v0.11: Spanish names of earlier versions (Gemelo, ...)
    if ES2EN.get(name, name) != name:
        return __getattr__(ES2EN[name])
    raise AttributeError(name)
