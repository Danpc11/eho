"""Tests for v0.10.4: Bayesian field memory integrated into Twin, with certificate and sentinel."""
import copy

import pytest
import torch

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive", "advective"], "episodes_per_regime": 10,
                                  "samples_per_episode": 8, "validation_episodes": 20, "calibration_episodes": 120},
       "model": {"d": 24, "n_slices": 4}, "colony": {"n_agents": 2, "risk": 0.2},
       "training": {"epochs": 3, "device": "cpu"}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    g = Twin.from_config(CFG).train(verbose=False)
    g.fit_bayesian_memory(r=3, steps=60)
    return g


def _patient(g, n=8, regime="mixed", seed=5):
    ep = g.domain_variant(0).generate(1, n, regime, seed=seed)
    return {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}


def test_field_memory_is_default_and_predicts_fields(twin):
    from eho.bayes_memory import BayesianFieldMemory
    assert isinstance(twin.mem_bayes, BayesianFieldMemory)
    q, c = _patient(twin)
    r0 = twin.predict_bayes(q)
    assert torch.allclose(r0["fields"], r0["base_fields"]) and torch.allclose(r0["scalars"], r0["base"])
    r = twin.predict_bayes(q, c)
    assert r["fields"].shape == q["fields"].shape and (r["fields_std"] > 0).all()
    # also measuring the fields never increases the uncertainty (Loewner order)
    S_sc = twin.predict_bayes(q, c, use_fields=False)["Sigma"]
    assert torch.linalg.eigvalsh(S_sc - r["Sigma"]).min() > -1e-5
    assert not r["accepted"].any() and r["certificate"] is False          # not calibrated: covers nothing


def test_scalar_memory_still_available():
    from eho import Twin
    from eho.bayes_memory import BayesianFieldMemory
    g = Twin.from_config({**CFG, "colony": {"n_agents": 1}}).train(verbose=False)
    mb = g.fit_bayesian_memory(r=2, steps=10, fields=False)
    assert not isinstance(mb, BayesianFieldMemory)
    q, c = _patient(g)
    assert "fields" not in g.predict_bayes(q, c)


def test_certificate_is_per_protocol_and_bound_to_memory(twin):
    g = copy.deepcopy(twin)
    info = g.calibrate_bayes(protocols=[1, 2])
    assert set(info) == {1, 2} and all(i["n_calibration"] > 0 for i in info.values())
    q, c = _patient(g)
    r = g.predict_bayes(q, c)
    cert = g.cert_bayes[2]
    assert r["k_context_used"] == 2 and cert.delta == pytest.approx(g.cfg.colony.delta / 2)   # δ per protocol
    assert torch.equal(r["accepted"], cert.support(r["std"]) >= cert.threshold) or not cert.info["certificate"]
    # k = 3 has no certificate: accepts nothing
    q3, c3 = {k: v[3:] for k, v in q.items()}, {k: torch.cat([c[k], q[k][:1]]) for k in q}
    assert not g.predict_bayes(q3, c3)["accepted"].any()
    # if the memory changes, the certificate is no longer valid
    with torch.no_grad():
        g.mem_bayes.log_sigma.add_(0.01)
    assert not g.predict_bayes(q, c)["accepted"].any()


def test_certificate_refuses_when_failures_are_frequent(twin):
    g = copy.deepcopy(twin)
    g.cfg.colony.tolerance = 1e-4                                       # almost everything fails
    info = g.calibrate_bayes()
    assert not info[2]["certificate"]
    q, c = _patient(g)
    assert not g.predict_bayes(q, c)["accepted"].any()


def test_certificate_requires_disjoint_reference_and_calibration(twin):
    g = copy.deepcopy(twin)
    cal = g.calibration_data()
    with pytest.raises(Exception):
        g.calibrate_bayes(calib=cal, reference=cal)


def test_sentinel_controls_false_alarms_and_sees_hidden_change(twin):
    g = copy.deepcopy(twin)
    g.calibrate_bayes_sentinel(alpha=0.1)
    known = g.domain_variant(0).generate(40, 8, "diffusive", seed=321)
    v = g.monitor_bayes(known)
    false = sum(e == "out_of_distribution" for e in v["states"]) / len(v["states"])
    assert false <= 0.25                                                 # α = 0.1, with sampling slack
    changed = copy.deepcopy(known)
    changed["scalars"] = changed["scalars"] * 3.0 + 1.0               # same inputs, different response
    assert all(e == "out_of_distribution" for e in g.monitor_bayes(changed)["states"])
    with torch.no_grad():
        g.mem_bayes.log_sigma.add_(0.01)
    with pytest.raises(RuntimeError):
        g.monitor_bayes(known)


def test_certificate_and_sentinel_survive_save_and_load(twin, tmp_path):
    from eho import Twin
    g = copy.deepcopy(twin)
    g.calibrate_bayes(signal="bayes+ensemble")
    g.calibrate_bayes_sentinel(alpha=0.1)
    q, c = _patient(g)
    r = g.predict_bayes(q, c)
    ds = g.domain_variant(0).generate(6, 8, "mixed", seed=9)
    p = g.monitor_bayes(ds)["p_value"]
    for mode, pk in (("deployment", False), ("resume", True)):
        g.save(tmp_path / f"{mode}.eho", mode=mode)
        h = Twin.load(tmp_path / f"{mode}.eho", allow_pickle=pk)
        r2 = h.predict_bayes(q, c)
        assert torch.allclose(r["fields"], r2["fields"], atol=1e-6) and torch.equal(r["accepted"], r2["accepted"])
        assert h.cert_bayes[2].signal == "bayes+ensemble"
        assert torch.allclose(p, h.monitor_bayes(ds)["p_value"], equal_nan=True)


# ------------------------------------------------------------------ composite rule (sentinel + certificate)
def test_context_surprise_is_order_invariant_and_needs_context(twin):
    from eho.bayes_system import features, context_surprise
    ep = twin.domain_variant(0).generate(1, 5, "mixed", seed=11)
    R = features(twin.mem_bayes, twin.agents, ep)
    a = context_surprise(twin.mem_bayes, R, ep["scalars"], torch.arange(4), ep["fields"])
    b = context_surprise(twin.mem_bayes, R, ep["scalars"], torch.tensor([3, 1, 0, 2]), ep["fields"])
    assert a == pytest.approx(b, rel=1e-5) and a > 0
    assert context_surprise(twin.mem_bayes, R, ep["scalars"], torch.arange(0)) != context_surprise(
        twin.mem_bayes, R, ep["scalars"], torch.arange(0))                        # NaN


def test_composite_rule_rejects_alarmed_patients_and_survives_save(twin, tmp_path):
    from eho import Twin
    g = copy.deepcopy(twin)
    g.calibrate_bayes(protocols=[0, 2], composite=True, alpha_sentinel=0.1)
    assert g.cert_bayes[0].sentinel is None and g.cert_bayes[2].sentinel is not None
    q, c = _patient(g)
    r = g.predict_bayes(q, c)
    assert r["composite"] and 0 < r["p_context_sentinel"] <= 1
    bad = {k: v.clone() for k, v in c.items()}
    bad["scalars"][0] = bad["scalars"][0] * 4.0 + 2.0                     # the context contradicts itself
    rm = g.predict_bayes(q, bad)
    assert rm["p_context_sentinel"] <= 0.1 and not rm["accepted"].any()
    for mode, pk in (("deployment", False), ("resume", True)):
        g.save(tmp_path / f"c_{mode}.eho", mode=mode)
        h = Twin.load(tmp_path / f"c_{mode}.eho", allow_pickle=pk)
        r2 = h.predict_bayes(q, c)
        assert r2["composite"] and r2["p_context_sentinel"] == pytest.approx(r["p_context_sentinel"])
        assert torch.equal(r["accepted"], r2["accepted"])


def test_composite_calibration_sets_must_be_disjoint(twin):
    g = copy.deepcopy(twin)
    cal = g.calibration_data()
    with pytest.raises(Exception):
        g.calibrate_bayes(composite=True, calib=cal, calib_sentinel=cal)


def test_context_signal_inflates_uncertainty_and_is_certified(twin):
    from eho.bayes_system import inflate_by_context
    d = torch.tensor([[1.0, 2.0]])
    assert torch.equal(inflate_by_context(d, 0.3), d) and torch.equal(inflate_by_context(d, float("nan")), d)
    assert torch.allclose(inflate_by_context(d, 4.0), 2 * d)
    g = copy.deepcopy(twin)
    q, c = _patient(g)
    base = g.predict_bayes(q, c)["std"]
    g.calibrate_bayes(protocols=[2], signal="bayes+context", composite=True)
    r = g.predict_bayes(q, c)
    assert (r["std"] >= base - 1e-6).all() and r["context_surprise"] > 0
    assert torch.allclose(r["std"], inflate_by_context(base, r["context_surprise"]))


# ------------------------------------------------------------------ configurable base predictor
@pytest.mark.parametrize("predictor", ["fno", "deeponet"])
def test_operator_predictor_full_system_and_safe_save(predictor, tmp_path):
    from eho import Twin
    from eho.operators import Operator
    cfg = {**CFG, "domain": {**CFG["domain"], "name": "burgers1d", "regimes": ["viscous", "low_viscosity"],
                              "validation_episodes": 20},
           "model": {"predictor": predictor}, "colony": {"n_agents": 2, "risk": 0.2}}
    g = Twin.from_config(cfg).train(verbose=False)
    assert all(isinstance(a, Operator) for a in g.agents) and g.value is None
    g.fit_bayesian_memory(r=3, steps=30)
    g.calibrate_bayes(protocols=[2], signal="bayes+context", composite=True)
    g.calibrate_bayes_sentinel(alpha=0.1)
    ep = g.domain_variant(0).generate(1, 8, "intermediate", seed=5)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    r = g.predict_bayes(q, c)
    assert r["fields"].shape == q["fields"].shape and r["composite"]
    with pytest.raises(RuntimeError, match="EHO"):
        g.propose(ep)
    with pytest.raises(RuntimeError, match="base predictor"):
        g.incorporate(ep)
    g.save(tmp_path / "m.eho", mode="deployment")                     # safe format, no pickle
    h = Twin.load(tmp_path / "m.eho")
    r2 = h.predict_bayes(q, c)
    assert torch.allclose(r["scalars"], r2["scalars"], atol=1e-5) and torch.equal(r["accepted"], r2["accepted"])
    assert h.cfg.model.predictor == predictor
