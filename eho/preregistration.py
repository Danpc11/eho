"""Preregistration of the analysis (v0.10): values fixed before seeing the definitive results.

    python3 -m eho.preregistration        # prints the fingerprint and whether it is confirmed
"""
import hashlib
from pathlib import Path

import yaml

PATH = Path(__file__).resolve().parent.parent / "configs" / "preregistration.yaml"


def load(path=None) -> dict:
    path = Path(path) if path else PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["fingerprint"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def for_domain(domain: str, path=None) -> dict:
    """Preregistered parameters of a domain, ready for the colony configuration."""
    p = load(path)
    tol = p["tolerance"].get(domain)
    if tol is None:
        raise KeyError(f"there is no preregistered tolerance for domain '{domain}'")
    return {"risk": p["abstention"]["risk"], "delta": p["abstention"]["delta"],
            "protocols": list(p["abstention"]["protocols"]), "absolute_tolerance": list(tol["values"]),
            "relative_margin": p["non_inferiority"]["relative_margin"], "fingerprint": p["fingerprint"],
            "confirmed": bool(p.get("confirmed", False))}


def require_confirmed(path=None):
    p = load(path)
    if not p.get("confirmed", False):
        raise RuntimeError("The preregistration is not confirmed: review configs/preregistration.yaml and set "
                           "`confirmed: true` before launching the definitive runs.")
    return p


if __name__ == "__main__":
    p = load()
    print(f"fingerprint: {p['fingerprint']}\nconfirmed: {p.get('confirmed', False)}")
