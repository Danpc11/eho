"""v0.12.2: fixes from the external code review (certificate with missing values, NaN predictions, memory and
certificate on the same patients, missing measured fields, preregistration in the installed package)."""
import pytest
import torch

from eho import Twin
from eho.bayes_system import ALARM_SUPPORT, BayesCertificate, ContextSentinel
from eho.domains import concat
from eho.domains.base import subset

CFG = {"name": "t", "domain": {"name": "glucose", "regimes": ["healthy", "t2d"], "episodes_per_regime": 12,
                               "samples_per_episode": 6, "validation_episodes": 4, "calibration_episodes": 30},
       "colony": {"n_agents": 2}, "training": {"epochs": 2, "device": "cpu"}}


@pytest.fixture(scope="module")
def twin():
    g = Twin.from_config(CFG).train(verbose=False)
    g.fit_bayesian_memory(r=4, steps=50)
    return g


def test_missing_true_value_counts_as_failure():
    c = BayesCertificate(2, fail_scale=[1.0, 1.0])
    pred = torch.tensor([[1.0, 1.0], [1.0, 1.0], [float("nan"), 1.0]])
    y = torch.tensor([[1.0, 1.0], [float("nan"), float("nan")], [1.0, 1.0]])
    assert c.fails(pred, y).tolist() == [False, True, True]


def test_nan_uncertainty_or_sentinel_never_accepted():
    sen = ContextSentinel(2, alpha=0.1)
    sen.cal = torch.arange(20.0)
    c = BayesCertificate(2, fail_scale=[1.0, 1.0], sentinel=sen)
    std = torch.tensor([[0.1, 0.1], [float("nan"), 0.1]])
    a = c.support(std, p_sentinel=0.9)
    assert a[0] > ALARM_SUPPORT / 2 and a[1] <= ALARM_SUPPORT / 2
    # a missing or NaN p-value of the sentinel is an alarm under the composite rule
    assert (c.support(std[:1], p_sentinel=float("nan")) <= ALARM_SUPPORT / 2).all()
    assert (c.support(std[:1], p_sentinel=None) <= ALARM_SUPPORT / 2).all()


def test_nan_prediction_is_not_accepted(twin):
    g = twin
    g.calibrate_bayes(protocols=[2])
    cert = g.cert_bayes[2]
    cert.threshold, cert.info["certificate"] = -float("inf"), True     # force "accept everything"
    std = torch.full((2, 2), 0.1)
    pred = torch.tensor([[5.0, 1.0], [float("nan"), 1.0]])
    ok = cert.accept(std, g.agents, g._mb(), pred=pred)
    assert ok.tolist() == [True, False]


def test_memory_and_certificate_cannot_share_patients(twin):
    g = twin
    d0 = g.domain_variant(0)
    calib = concat(*[d0.generate(1, 6, ["healthy", "t2d"][i % 2], 91_000 + i) for i in range(12)])
    g.fit_bayesian_memory(r=4, steps=20, data=calib)
    with pytest.raises(ValueError, match="fit the Bayesian memory"):
        g.calibrate_bayes(calib=calib, protocols=[2])
    with pytest.raises(ValueError, match="fit the Bayesian memory"):
        g.calibrate_bayes_sentinel(calib=calib, k=2, alpha=0.1)
    g.fit_bayesian_memory(r=4, steps=50)                  # restore the memory fitted on training data


def test_certificate_needs_the_measured_fields_it_was_calibrated_with(twin, tmp_path):
    g = twin
    g.calibrate_bayes(protocols=[2])
    cert = g.cert_bayes[2]
    assert cert.info["fields_used"] is True
    cert.threshold, cert.info["certificate"] = -float("inf"), True
    d0 = g.domain_variant(0)
    p = d0.generate(1, 3, "t2d", 92_000)
    ctx, q = subset(p, torch.arange(2)), subset(p, torch.tensor([2]))
    r = g.predict_bayes(q, ctx)
    assert r["certificate_protocol_met"] and bool(r["accepted"][0])
    no_fields = {k: v for k, v in ctx.items() if k != "fields"}
    r = g.predict_bayes(q, no_fields)
    assert not r["certificate_protocol_met"] and not bool(r["accepted"][0])
    nan_fields = {**ctx, "fields": ctx["fields"].clone()}
    nan_fields["fields"][0, 3] = float("nan")
    r = g.predict_bayes(q, nan_fields)
    assert not r["certificate_protocol_met"] and not bool(r["accepted"][0])
    nan_scalar = {**ctx, "scalars": ctx["scalars"].clone()}
    nan_scalar["scalars"][1, 0] = float("nan")
    assert not bool(g.predict_bayes(q, nan_scalar)["accepted"][0])


def test_memory_fit_record_survives_safe_save(twin, tmp_path):
    g = twin
    path = tmp_path / "g.eho"
    g.save(path, mode="deployment")
    h = Twin.load(path)
    assert h._bayes_mem_hashes == g._bayes_mem_hashes


def test_preregistration_is_packaged():
    import tomllib
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert "eho.configs" in cfg["packages"] and cfg["package-dir"]["eho.configs"] == "configs"
    assert "preregistration*.yaml" in cfg["package-data"]["eho.configs"]
