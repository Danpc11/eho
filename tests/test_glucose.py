"""v0.12: glucose domain (Dalla Man 2007 meal model) and the preregistration addendum."""
import torch

from eho.domains import create_domain
from eho.domains.glucose import regime_parameters, simulate_meal, MG_PER_MMOL


def _subject(regime):
    p = {k: torch.tensor([float(v)], dtype=torch.float64) for k, v in regime_parameters(regime).items()}
    p["kgri"], p["BW"] = p["kmax"].clone(), torch.tensor([78.0], dtype=torch.float64)
    return p


def test_reference_subjects_start_at_basal_and_t2d_responds_more():
    G = {r: simulate_meal(_subject(r), torch.tensor([75.0]), torch.tensor([1.0]))[0] for r in ("healthy", "t2d")}
    assert abs(G["healthy"][0] - 91.76) < 1e-6 and abs(G["t2d"][0] - 164.18) < 1e-6
    no_meal = simulate_meal(_subject("healthy"), torch.tensor([1e-6]), torch.tensor([1.0]))[0]
    assert (no_meal - 91.76).abs().max() < 0.5                         # basal state is a steady state
    assert G["t2d"].max() > G["healthy"].max() + 80                     # mg/dL
    assert 130 < G["healthy"].max() < 200 and G["healthy"][-1] < 120


def test_domain_shapes_regimes_and_shift():
    d = create_domain("glucose")
    ds = d.generate(3, 4, "t2d", seed=1)
    assert ds["points"].shape == (12, 49, 2) and ds["cond"].shape == (12, 4)
    assert ds["fields"].shape == (12, 49, 1) and ds["scalars"].shape == (12, 2)
    assert torch.isfinite(ds["fields"]).all() and (ds["scalars"] >= 0).all()
    i2h = 24
    assert torch.allclose(ds["scalars"][:, 0], ds["fields"][:, i2h, 0])
    assert torch.equal(ds["scalars"], d.generate(3, 4, "t2d", seed=1)["scalars"])    # reproducible
    hid = d.generate(20, 4, "insulin_deficient", seed=2)["scalars"][:, 0].mean()
    assert hid > d.generate(20, 4, "t2d", seed=2)["scalars"][:, 0].mean()
    big = create_domain("glucose", carb_range=(150.0, 250.0)).generate(2, 3, "healthy", seed=3)
    assert (big["cond"][:, 0] > (150 - 70) / 30 - 1e-5).all()


def test_preregistration_addendum_needs_both_confirmations():
    from eho.preregistration import for_domain
    g, b = for_domain("glucose"), for_domain("blood")
    assert g["absolute_tolerance"] == [1.23, 1.00] and g["risk"] == b["risk"] and g["delta"] == b["delta"]
    assert g["fingerprint"] != b["fingerprint"] and len(g["fingerprint"]) == 64
    assert g["confirmed"] is False                                       # the addendum is still a proposal
