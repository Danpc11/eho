"""Regression tests from the fourth external audit (v0.9.7)."""
import copy
import math
import sys

import pytest
import torch

from eho.sentinel import Sentinel
from eho.colony import ltt_grid
from eho.network import MicrovascularNetwork, PhaseSeparation

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 8,
                                  "samples_per_episode": 8, "validation_episodes": 4, "calibration_episodes": 40},
       "model": {"d": 24, "n_slices": 4},
       "colony": {"n_agents": 2, "calibration": "ltt", "risk": 0.3, "delta": 0.2, "protocols": [2, 5]},
       "training": {"epochs": 2, "device": "cpu"},
       "active": {"budget": 2, "finetune_epochs": 1, "replay": 4, "total_budget": 8}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    return Twin.from_config(CFG).train(verbose=False)


def test_evaluate_uses_certificate_of_its_protocol(twin):
    ds = twin.domain_variant(0).generate(4, 8, "diffusive", seed=11)
    twin.evaluate_collective(ds, k=5)
    with pytest.raises(ValueError):
        twin.evaluate_collective(ds, k=3)                                   # no calibration for k = 3
    g = copy.deepcopy(twin)
    g.predictors[5].threshold, g.predictors[2].threshold = float("inf"), -float("inf")
    for p in g.predictors.values():
        p.ltt_info["certificate"] = True
    assert g.evaluate_collective(ds, k=5)["coverage"] == 0.0 and g.evaluate_collective(ds, k=2)["coverage"] == 1.0


def test_same_inspection_in_calibration_and_deployment(twin):
    """With 5 measurements, predict() and the calibration compute the SAME inspection error."""
    from eho.hive import predict_with_inspection, context_inspection
    from eho.domains.base import split_episodes, subset
    ep = twin.domain_variant(0).generate(1, 8, "diffusive", seed=31)
    P, Y, CE = predict_with_inspection(twin.agents, ep, k=5)
    ctx, qry = split_episodes(ep, 5, 0)
    assert torch.allclose(CE[:, 0], context_inspection(twin.agents, subset(ep, ctx)), atol=1e-6)
    r = twin.predict(subset(ep, qry), context=subset(ep, ctx))
    assert torch.allclose(r["per_agent"], P, atol=1e-5) and r["protocol_matches"] and r["k_context_used"] == 5
    pred, ok, support, _ = twin._certify(P, CE, 5)
    assert torch.allclose(r["support"], support, atol=1e-6) and torch.equal(r["accepted"], ok)


def test_context_must_belong_to_query_patient(twin):
    d0 = twin.domain_variant(0)
    a, b = d0.generate(1, 8, "diffusive", seed=31), d0.generate(1, 8, "diffusive", seed=32)
    b["episode"] = b["episode"] + 7
    with pytest.raises(ValueError):
        twin.predict({k: v[2:] for k, v in a.items()}, context={k: v[:2] for k, v in b.items()})   # another patient
    with pytest.raises(ValueError):
        twin.predict({k: v[:4] for k, v in a.items()}, context={k: v[:2] for k, v in a.items()})   # repeated samples


def test_certificate_is_bound_to_model_and_described(twin):
    c = twin.protocol["certificate"]
    assert c["delta_per_protocol"] == pytest.approx(0.1) and c["joint_delta"] == pytest.approx(0.2)   # δ split
    assert {"context_selection", "statistical_unit", "error", "tolerance", "risk", "distribution"} <= set(c)
    g = copy.deepcopy(twin)
    ep = g.domain_variant(0).generate(1, 8, "diffusive", seed=31)
    q, ctx = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    assert g.predict(q, context=ctx)["model_matches"]
    with torch.no_grad():
        next(g.agents[0].parameters()).add_(1e-3)                          # the model is no longer the certified one
    r = g.predict(q, context=ctx)
    assert not r["model_matches"] and not r["accepted"].any()


def test_audit_covers_incorporated_data_and_current_validation(twin):
    g = copy.deepcopy(twin)
    calib = g.calibration_data()
    stolen = {k: v[calib["episode"] < 2] for k, v in calib.items()}        # 2 calibration patients
    g.cfg.active.recalibrate = False
    g.incorporate(stolen)
    with pytest.raises(ValueError):
        g.audit_splits(calib)                                        # they already influenced the model
    with pytest.raises(ValueError):
        twin.audit_splits(calib, val=calib)                        # the validation passed in is audited


def test_manifest_cannot_override_and_costs_validated(twin):
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(4, 8, "diffusive", seed=3)
    A = {k: v[cand["episode"] < 2] for k, v in cand.items()}
    for bad in (-10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            g.incorporate(A, cost=bad)
    g.cfg.active.cost_budget = 100.0
    with pytest.raises(ValueError):
        g.incorporate(A)                                                     # cost is mandatory
    g.incorporate(A, cost=4.0, manifest={"id": "other", "round_no": 99}, ids=["mirheo-v1-s3-a", "mirheo-v1-s3-b"])
    r = g.registry[0]
    assert r["id"] == "mirheo-v1-s3-a" and r["round_no"] != 99 and r["metadata"]["id"] == "other" and len(r["fingerprint"]) == 40
    with pytest.raises(ValueError):
        g.incorporate(A, cost=1.0, ids=["x", "y"])                          # same data with another id: the fingerprint detects it


def test_reserve_before_running(twin):
    g = copy.deepcopy(twin)
    g.cfg.active.cost_budget = 10.0
    assert g.reserve(6, cost=8.0)["reserved_conditions"] == 6 and g.remaining_budget() == 2
    with pytest.raises(ValueError):
        g.reserve(3, cost=1.0)                                            # 3 more do not fit
    with pytest.raises(ValueError):
        g.reserve(1, cost=5.0)                                            # nor that cost
    cand = g.domain_variant(0).generate(2, 8, "diffusive", seed=3)
    g.incorporate(cand, cost=3.0)
    assert g._reserved == 4 and g._simulations_used == 2
    g.release()
    assert g.remaining_budget() == 6


def test_shear_coupled_convergence_checks_flow():
    """A single vessel: H does not change, but the flow does until viscosity and shear agree."""
    net = MicrovascularNetwork(2, [(0, 1)], [500.0], [10.0], {0: 30.0, 1: 0.0}, {0: 0.4})
    visc = lambda D, H, g: 1.0 + 3.0 / (1.0 + 0.05 * g)
    r = net.solve(visc, PhaseSeparation(), shear_coupled=True, shear0=100.0)
    assert r["valid"] and r["iterations"] > 1
    q = float(r["Q"].abs()[0])
    eta = float(visc(net.D, r["H"], net.apparent_shear(r["Q"]))[0])
    q_recalc = math.pi * 10.0 ** 4 * 30.0 / (128.0 * eta * 500.0)
    assert abs(q - q_recalc) / q < 1e-4                                     # before: 10.8 % discrepancy
    assert not net.solve(visc, PhaseSeparation(), shear_coupled=True, iters=1)["valid"]


def test_negative_viscosity_rejected_and_dissipation_reported():
    net = MicrovascularNetwork(2, [(0, 1)], [500.0], [10.0], {0: 30.0, 1: 0.0}, {0: 0.4})
    with pytest.raises(ValueError):
        net.solve(lambda D, H: -torch.ones_like(D), PhaseSeparation())
    with pytest.raises(ValueError):
        net.solve(lambda D, H: torch.zeros_like(D), PhaseSeparation())
    r = net.solve(lambda D, H: 1.0 + 2.5 * H, PhaseSeparation())
    assert r["dissipation"] > 0 and r["checks"]["nonnegative_dissipation"] and r["checks"]["positive_viscosity"]


def test_non_inferiority_requires_real_pairs():
    sys.path.insert(0, "analysis")
    from stats import non_inferiority
    with pytest.raises(ValueError):
        non_inferiority([0.1], [0.2] * 5, margin=0.01)                      # before: NumPy broadcasting and "non-inferior"
    with pytest.raises(ValueError):
        non_inferiority([0.1] * 5, [float("nan")] * 5, margin=0.01)
    with pytest.raises(ValueError):
        non_inferiority([0.1] * 5, [0.1] * 5, margin=-1)
    ref = {s: 0.50 + 0.01 * (s % 3) for s in range(8)}
    r = non_inferiority({s: v + 0.004 + 0.001 * (s % 2) for s, v in ref.items()}, ref, margin=0.02)
    assert r["no_inferior"] is True and r["n"] == 8 and r["seeds"] == list(range(8))
    assert non_inferiority({0: 0.1, 1: 0.1}, {1: 0.1, 2: 0.1}, margin=0.02)["n"] == 1     # only the common seed


def test_pickle_disabled_by_default(twin, tmp_path):
    from eho import Twin
    twin.save(tmp_path / "r.eho", mode="resume")
    with pytest.raises(RuntimeError):
        Twin.load(tmp_path / "r.eho")
    assert Twin.load(tmp_path / "r.eho", allow_pickle=True).training_data is not None


def test_export_integrity_hash(twin, tmp_path):
    from eho import Twin
    twin.save(tmp_path / "s.eho")
    state = torch.load(tmp_path / "s.eho", weights_only=True)
    k = next(k for k, v in state["agents"][0]["state"].items() if v.dtype.is_floating_point and v.numel() > 4)
    state["agents"][0]["state"][k] = state["agents"][0]["state"][k] + 1e-3
    torch.save(state, tmp_path / "t.eho")
    with pytest.raises(RuntimeError):
        Twin.load(tmp_path / "t.eho")                                   # altered weights: rejected
    assert Twin.load(tmp_path / "s.eho").protocol["fingerprint"] == twin.protocol["fingerprint"]


def test_ltt_grid_falls_back_instead_of_abstaining():
    ref = torch.rand(100)
    assert ltt_grid(ref, 90, 0.1, 0.1, reference_fail=torch.ones(100, dtype=torch.bool)) != []


def test_sentinel_insufficient_evidence_and_equal_false_alarm():
    c = Sentinel([], torch.ones(1), alpha=0.1)
    c.cal_ep = torch.linspace(0.5, 1.5, 49)
    c.fingerprint, c.current = None, lambda: True
    c.episode_scores = lambda ds, idx=None, seed=0: (torch.tensor([1.0, 9.0, float("nan")]), None, torch.arange(3))
    states, _ = c.patient_states(None)
    assert states == ["compatible", "out_of_distribution", "insufficient_evidence"]
    assert not c.patient_alarms(None)[0][2]
    known = torch.randn(999)
    thr = Sentinel.threshold_at_false_alarm(known, 0.05)
    assert abs(float((torch.randn(200000) > thr).float().mean()) - 0.05) < 0.02
    assert Sentinel.threshold_at_false_alarm(torch.randn(5), 0.05) == float("inf")      # too few: no alarm


def test_armijo_guarantees_energy_descent(twin):
    m = copy.deepcopy(twin.agents[0]).eval()
    ep = twin.domain_variant(0).generate(3, 8, "diffusive", seed=5)
    assert m.energy_trace(ep)["violation_fraction"] == 0.0               # default step: no violations
    m.core.alpha = 20.0                                                     # absurd step
    assert m.energy_trace(ep)["violation_fraction"] > 0.0                # the fixed step does violate
    m.core.step_mode = "armijo"
    t = m.energy_trace(ep)
    assert t["violation_fraction"] == 0.0 and t["max_increase"] <= 1e-6   # guaranteed by construction
