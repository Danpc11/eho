"""Preregistration of the analysis (v0.10): values fixed before seeing the definitive results.

    python3 -m eho.preregistration        # prints the fingerprint and whether it is confirmed
"""
import hashlib
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parent.parent / "configs" / "preregistration.yaml"
_INSTALLED = Path(__file__).resolve().parent / "configs" / "preregistration.yaml"   # v0.12.2: installed package
PATH = _REPO if _REPO.exists() else _INSTALLED


def load(path=None) -> dict:
    path = Path(path) if path else PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["fingerprint"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def addendum_path(domain: str, path=None) -> Path:
    """v0.12: a domain added after the confirmation has its own file, configs/preregistration_<domain>.yaml."""
    base = Path(path) if path else PATH
    return base.with_name(f"{base.stem}_{domain}.yaml")


def for_domain(domain: str, path=None) -> dict:
    """Preregistered parameters of a domain, ready for the colony configuration. A domain added by an
    addendum takes everything from the main file except its tolerance; it counts as confirmed only if both
    files are, and the fingerprint covers both."""
    p = load(path)
    tol, confirmed, fingerprint = p["tolerance"].get(domain), bool(p.get("confirmed", False)), p["fingerprint"]
    if tol is None:
        extra = addendum_path(domain, path)
        if extra.exists():
            a = load(extra)
            tol = a["tolerance"].get(domain)
            confirmed = confirmed and bool(a.get("confirmed", False))
            fingerprint = hashlib.sha256((p["fingerprint"] + a["fingerprint"]).encode()).hexdigest()
    if tol is None:
        raise KeyError(f"there is no preregistered tolerance for domain '{domain}'")
    return {"risk": p["abstention"]["risk"], "delta": p["abstention"]["delta"],
            "protocols": list(p["abstention"]["protocols"]), "absolute_tolerance": list(tol["values"]),
            "relative_margin": p["non_inferiority"]["relative_margin"], "fingerprint": fingerprint,
            "confirmed": confirmed}


def require_confirmed(path=None):
    p = load(path)
    if not p.get("confirmed", False):
        raise RuntimeError("The preregistration is not confirmed: review configs/preregistration.yaml and set "
                           "`confirmed: true` before launching the definitive runs.")
    return p


if __name__ == "__main__":
    p = load()
    print(f"fingerprint: {p['fingerprint']}\nconfirmed: {p.get('confirmed', False)}")
