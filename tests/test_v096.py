"""Tests for v0.9.6: bugs that persisted after the third audit."""
import copy
import sys

import pytest
import torch

from eho.sentinel import Sentinel
from eho.network import MicrovascularNetwork

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 8,
                                  "samples_per_episode": 6, "validation_episodes": 4, "calibration_episodes": 30},
       "model": {"d": 24, "n_slices": 4},
       "colony": {"n_agents": 2, "calibration": "ltt", "risk": 0.3, "delta": 0.2, "protocols": [0, 2]},
       "training": {"epochs": 2, "device": "cpu"},
       "active": {"budget": 2, "finetune_epochs": 1, "replay": 4, "total_budget": 8}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    return Twin.from_config(CFG).train(verbose=False)


def test_safe_deployment_roundtrip(twin, tmp_path):
    from eho import Twin
    ep = twin.domain_variant(0).generate(1, 6, "diffusive", seed=31)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    r = twin.predict(q, context=c)
    twin.save(tmp_path / "s.eho")
    torch.load(tmp_path / "s.eho", weights_only=True)                    # readable without executing code
    h = Twin.load(tmp_path / "s.eho", allow_pickle=False)
    r2 = h.predict(q, context=c)
    assert torch.equal(r["scalars"], r2["scalars"]) and torch.equal(r["fields"], r2["fields"])
    assert torch.equal(r["accepted"], r2["accepted"]) and h.protocol == twin.protocol
    with pytest.raises(RuntimeError):
        h.propose(ep)                                                   # deployment: inference only
    with pytest.raises(RuntimeError):
        h.incorporate(ep)
    twin.save(tmp_path / "p.eho", mode="resume")
    with pytest.raises(RuntimeError):
        Twin.load(tmp_path / "p.eho", allow_pickle=False)         # a pickle does not get in through the safe path
    g2 = copy.deepcopy(twin)
    for a in g2.agents:
        a.compact()
    g2.save(tmp_path / "c.eho")
    assert torch.equal(g2.predict(q, context=c)["scalars"],
                       Twin.load(tmp_path / "c.eho", allow_pickle=False).predict(q, context=c)["scalars"])


def test_certificate_per_context_protocol(twin):
    assert set(twin.predictors) == {0, 2} and twin.protocol["protocols"] == [0, 2]
    ep = twin.domain_variant(0).generate(1, 6, "diffusive", seed=31)
    q = {k: v[3:] for k, v in ep.items()}
    assert twin.predict(q)["protocol_matches"]                                          # k = 0 certified
    assert twin.predict(q, context={k: v[:2] for k, v in ep.items()})["protocol_matches"]
    r1 = twin.predict(q, context={k: v[:1] for k, v in ep.items()})                      # k = 1 not calibrated
    assert not r1["protocol_matches"] and not r1["accepted"].any()


def test_unique_simulation_ids_and_manifest(twin):
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(2, 6, "diffusive", seed=3)
    g.incorporate(cand, cost=3.0, manifest={"simulator_version": "x1", "seed": 3})
    assert len(g.registry) == 2 and g.registry[0]["metadata"]["simulator_version"] == "x1" and g.registry[0]["cost"] == 1.5
    assert "finetune_seconds" in g.history[-1]
    used = g._simulations_used
    with pytest.raises(ValueError):
        g.incorporate(cand)                                               # the same simulation twice
    assert g._simulations_used == used and len(g.registry) == 2     # and it was not counted


def test_disconnected_network_rejected():
    with pytest.raises(ValueError):
        MicrovascularNetwork(5, [(0, 1), (1, 2), (3, 4)], [100.0] * 3, [8.0] * 3, {0: 10.0, 2: 0.0}, {0: 0.45})
    MicrovascularNetwork(3, [(0, 1), (1, 2)], [100.0] * 2, [8.0] * 2, {0: 10.0, 2: 0.0}, {0: 0.45})


def test_energy_trace_reports_discrete_violations(twin):
    ep = twin.domain_variant(0).generate(2, 6, "diffusive", seed=5)
    t = twin.agents[0].energy_trace(ep)
    assert t["energies"].shape == (4, 12) and 0.0 <= t["violation_fraction"] <= 1.0   # 3 steps + initial, 12 samples


def test_cusum_baseline():
    c = Sentinel([], torch.ones(1))
    c.cal = torch.randn(500).abs().clamp(min=1e-3).sort().values
    torch.manual_seed(0)
    normal = c.cusum(torch.randn(30).abs().clamp(min=1e-3))
    change = c.cusum(8 * torch.randn(30).abs().clamp(min=1e-3))
    assert change > normal + 5


def test_non_inferiority():
    sys.path.insert(0, "analysis")
    from stats import non_inferiority
    ref = [0.50, 0.52, 0.49, 0.51, 0.50, 0.53, 0.48, 0.50]
    assert non_inferiority([x + 0.005 for x in ref], ref, margin=0.02)["no_inferior"] is True
    assert non_inferiority([x + 0.05 for x in ref], ref, margin=0.02)["no_inferior"] is False
    assert non_inferiority(ref[:3], ref[:3], margin=0.02)["no_inferior"] is None       # too few seeds


def test_informed_ltt_grid_is_valid_and_more_powerful():
    """The grid informed by reference data keeps risk control and certifies more."""
    from eho.colony import ltt_grid, ltt_threshold
    g = torch.Generator().manual_seed(0)
    viol, cert_inf, cert_blind = 0, 0, 0
    for _ in range(150):
        ref, s = torch.rand(200, generator=g), torch.rand(90, generator=g)
        pf = lambda x: 0.55 * (1 - x) ** 1.5                           # ~22 % failures in total
        fref, fail = torch.rand(200, generator=g) < pf(ref), torch.rand(90, generator=g) < pf(s)
        thr, info = ltt_threshold(s, fail, 0.2, 0.1, grid=ltt_grid(ref, 90, 0.2, 0.1, reference_fail=fref))
        cert_inf += int(info["certificate"])
        cert_blind += int(ltt_threshold(s, fail, 0.2, 0.1, grid=ltt_grid(ref, 90, 0.2, 0.1))[1]["certificate"])
        s2 = torch.rand(20000, generator=g)
        acc = s2 >= thr
        viol += int(acc.any() and (torch.rand(20000, generator=g) < pf(s2))[acc].float().mean() > 0.2)
    assert viol / 150 <= 0.1 + 0.04
    assert cert_inf > 0 and cert_inf >= cert_blind
