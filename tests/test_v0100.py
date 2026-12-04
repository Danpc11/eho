"""Tests for v0.10: Bayesian memory, measurement design, measured gain and preregistration."""
import copy

import pytest
import torch

from eho.foraging import StoppingRule
from eho.bayes_memory import BayesianMemory, choose_measurements

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive", "advective"], "episodes_per_regime": 10,
                                  "samples_per_episode": 8, "validation_episodes": 4, "calibration_episodes": 40},
       "model": {"d": 24, "n_slices": 4}, "colony": {"n_agents": 2},
       "training": {"epochs": 3, "device": "cpu"},
       "active": {"budget": 4, "finetune_epochs": 1, "replay": 4, "gain": "measured"}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    g = Twin.from_config(CFG).train(verbose=False)
    g.fit_bayesian_memory(r=3, steps=60)
    return g


def _mb(seed=0, d=6, D=2, r=3):
    torch.manual_seed(seed)
    mb = BayesianMemory(d, D, r).double()
    return mb, mb.J(torch.randn(7, d, dtype=torch.float64)).detach(), torch.randn(7, D, dtype=torch.float64)


def test_posterior_uncertainty_never_increases():
    """Proposition: Σ_k ⪯ Σ_{k-1} (no measurement increases the posterior uncertainty)."""
    mb, J, e = _mb()
    with torch.no_grad():
        prev = mb.posterior(J[:0], e[:0])[1]
        for k in range(1, 8):
            S = mb.posterior(J[:k], e[:k])[1]
            assert torch.linalg.eigvalsh(prev - S).min() > -1e-10
            prev = S


def test_kalman_equals_batch_and_is_order_invariant():
    mb, J, e = _mb(1)
    with torch.no_grad():
        mB, SB = mb.posterior(J, e)
        for order in (range(7), reversed(range(7))):
            m, S = mb.posterior(J[:0], e[:0])
            for i in order:
                m, S = mb.kalman_update(m, S, J[i], e[i])
            assert torch.allclose(m, mB, atol=1e-9) and torch.allclose(S, SB, atol=1e-9)
        assert torch.allclose(mb.posterior_after(mb.posterior(J[:3], e[:3])[1], J[3]), mb.posterior(J[:4], e[:4])[1], atol=1e-9)


def test_design_criteria_are_consistent():
    mb, J, e = _mb(2)
    with torch.no_grad():
        S0 = torch.eye(3, dtype=torch.float64)
        assert all(float(mb.eig(S0, J[i])) >= -1e-12 and float(mb.delta_G(S0, J[i], J[5:])) >= -1e-12 for i in range(5))
        var = lambda S: float(torch.einsum("tdr,rs,tds->", J[5:], S, J[5:]))
        # Δ_G is exactly the reduction of the target variance
        assert abs(float(mb.delta_G(S0, J[0], J[5:])) - (var(S0) - var(mb.posterior_after(S0, J[0])))) < 1e-9
        idx, S = choose_measurements(mb, J[:5], J[5:], n=2, criterion="target")
        best = min(var(mb.posterior_after(S0, J[i])) for i in range(5))
        assert abs(var(mb.posterior_after(S0, J[idx[0]])) - best) < 1e-12          # the first step is the optimum
        costly = torch.tensor([1.0] * 5); costly[idx[0]] = 1e6                          # if that measurement is very costly, it is not chosen
        assert choose_measurements(mb, J[:5], J[5:], n=1, cost=costly)[0][0] != idx[0]
        with pytest.raises(ValueError):
            choose_measurements(mb, J[:5], None, n=1, criterion="target")


def test_twin_bayes_prediction_and_design(twin):
    ep = twin.domain_variant(0).generate(1, 12, "mixed", seed=5)
    obj, pool = {k: v[:4] for k, v in ep.items()}, {k: v[4:] for k, v in ep.items()}
    r0 = twin.predict_bayes(obj)
    assert torch.allclose(r0["scalars"], r0["base"]) and abs(r0["latent_uncertainty"] - 3.0) < 1e-6   # prior: trace = r
    r2 = twin.predict_bayes(obj, {k: v[:2] for k, v in pool.items()})
    assert r2["latent_uncertainty"] < r0["latent_uncertainty"] and (r2["std"] <= r0["std"] + 1e-6).all()
    d_obj = twin.design_measurements(pool, obj, n=2, criterion="target")
    d_random = twin.design_measurements(pool, obj, n=2, criterion="random")
    assert len(set(d_obj["indices"])) == 2 and d_obj["target_variance"] <= d_random["target_variance"] + 1e-6
    g = copy.deepcopy(twin)
    with torch.no_grad():
        next(g.agents[0].parameters()).add_(1e-3)
    with pytest.raises(RuntimeError):
        g.predict_bayes(obj)                                                       # different agents: refit


def test_measured_gain_rule():
    r = StoppingRule(tau=4, giving_up=2, n_min=4)
    r.register_measured(0.20, 4, risk_before=1.0); assert r.resume()            # learns
    r.register_measured(0.10, 4, risk_before=0.8); assert r.resume()
    r.register_measured(0.001, 4, risk_before=0.7); assert r.resume()           # 1st round without gain
    r.register_measured(-0.02, 4, risk_before=0.7)                                 # forgetting: not useful either
    assert not r.resume() and abs(r.mean_rate - 0.281 / 20) < 1e-9
    with pytest.raises(ValueError):
        StoppingRule().register_measured(float("nan"), 4)


def test_twin_measured_gain_flow(twin):
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(4, 8, "mixed", seed=3)
    n_tr0 = sum(d["episode"].unique().numel() for d in (getattr(g, "_accumulated", None) or [[]])[0])
    g.incorporate(cand)
    h = g.history[-1]
    assert h["measured_gain"] is not None and h["reference_risk_before"] > 0
    assert len(g._reference) == 1 and g._reference[0]["episode"].unique().numel() == 1   # 1 of 4 held out
    assert sum(d["episode"].unique().numel() for d in g._accumulated[0]) - n_tr0 == 3        # learns from 3
    assert g.stopping.n == 4 and g._simulations_used == 4                                 # but 4 were paid for


def test_preregistration_and_absolute_tolerance():
    from eho.preregistration import load, for_domain, require_confirmed
    from eho import Twin
    p = load()
    assert len(p["fingerprint"]) == 64 and p["seeds"] == list(range(1000, 1010))
    pre = for_domain("advdiff1d")
    tol = pre["absolute_tolerance"]                    # v0.10.4: [0.044, 0.18] (0.25 x population SD)
    assert len(tol) == 2 and all(t > 0 for t in tol) and 0 < pre["risk"] < 1
    if not p["confirmed"]:
        with pytest.raises(RuntimeError):
            require_confirmed()
    cfg = copy.deepcopy(CFG)
    cfg["colony"] = {"n_agents": 2, "calibration": "ltt", "risk": 0.3, "delta": 0.2,
                      "absolute_tolerance": pre["absolute_tolerance"]}
    cfg["active"]["gain"] = "surprise"
    g = Twin.from_config(cfg).train(verbose=False)
    assert torch.allclose(g.predictor.fail_scale, torch.tensor(tol))
    assert g.protocol["certificate"]["absolute_tolerance"] and g.protocol["certificate"]["tolerance"] == tol
    ds = g.domain_variant(0).generate(4, 8, "diffusive", seed=11)
    assert 0.0 <= g.evaluate_collective(ds)["coverage"] <= 1.0
