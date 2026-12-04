"""Regression tests from the third external audit (v0.9.5)."""
import copy

import pytest
import torch

from eho.sentinel import agents_fingerprint
from eho.domains import AdvectionDiffusion1D, assert_disjoint, episode_hashes
from eho.network import MicrovascularNetwork, PhaseSeparation

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 8,
                                  "samples_per_episode": 4, "validation_episodes": 4, "calibration_episodes": 30},
       "model": {"d": 24, "n_slices": 4}, "colony": {"n_agents": 2, "calibration": "ltt", "risk": 0.3, "delta": 0.2},
       "training": {"epochs": 2, "device": "cpu"},
       "active": {"budget": 2, "finetune_epochs": 1, "replay": 4, "total_budget": 8}}
VISC = lambda D, H: 1.0 + 2.5 * H


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    return Twin.from_config(CFG).train(verbose=False)


def test_boundary_node_with_throughflow():
    # three nodes with imposed pressure and a strong diameter reduction: blood LEAVES at node 1
    net = MicrovascularNetwork(3, [(0, 1), (1, 2)], [500.0, 500.0], [20.0, 5.0], {0: 30.0, 1: 10.0, 2: 0.0}, {0: 0.45})
    r = net.solve(VISC, PhaseSeparation())
    assert r["valid"] and abs(r["H_max"] - 0.45) < 1e-9           # before: H ~ 4000 and valid = True
    # the other way round blood ENTERS at node 1: without an inlet hematocrit it cannot be solved
    net = MicrovascularNetwork(3, [(0, 1), (1, 2)], [500.0, 500.0], [5.0, 20.0], {0: 30.0, 1: 25.0, 2: 0.0}, {0: 0.45})
    r = net.solve(VISC, PhaseSeparation())
    assert not r["valid"] and not r["checks"]["solved"]
    net = MicrovascularNetwork(3, [(0, 1), (1, 2)], [500.0, 500.0], [5.0, 20.0], {0: 30.0, 1: 25.0, 2: 0.0}, {0: 0.45, 1: 0.30})
    r = net.solve(VISC, PhaseSeparation())
    assert r["valid"] and 0.30 < float(r["H"][1]) < 0.45             # mixture of what arrives and what enters


def test_valid_flag_requires_physical_range():
    net = MicrovascularNetwork(3, [(0, 1), (1, 2)], [500.0, 500.0], [20.0, 5.0], {0: 30.0, 1: 10.0, 2: 0.0}, {0: 0.45})
    r = net.solve(VISC, PhaseSeparation())
    H = r["H"].clone(); H[1] = 4000.0
    v = net._validity(r["p"], r["Q"], H, r["rbc_flux"], True, 0.0, 1e-6)
    assert not v["valid"] and not v["checks"]["H_in_range"] and not v["checks"]["identity"]
    H[1] = float("nan")
    assert not net._validity(r["p"], r["Q"], H, r["rbc_flux"], True, 0.0, 1e-6)["checks"]["finite"]


def test_parent_diameter_gradient():
    def run(D):
        net = MicrovascularNetwork(4, [(0, 1), (1, 2), (1, 3)], [500.0] * 3, [10.0, 8.0, 5.0],
                                   {0: 30.0, 2: 0.0, 3: 0.0}, {0: 0.45})
        net.D = D
        return net.solve(lambda D_, H: 1.0 + 2.5 * H, PhaseSeparation(), tol=1e-12, iters=400)["H"]
    D = torch.tensor([10.0, 8.0, 5.0], dtype=torch.float64, requires_grad=True)
    g, = torch.autograd.grad(run(D)[2], D)
    e = torch.zeros(3, dtype=torch.float64); e[0] = 1e-3
    fd = float((run((D + e).detach())[2] - run((D - e).detach())[2]) / 2e-3)
    assert abs(fd) > 1e-6 and abs(float(g[0]) - fd) < 2e-2 * abs(fd)     # the parent vessel diameter matters


def test_shear_coupled_solve():
    net = MicrovascularNetwork(4, [(0, 1), (1, 2), (1, 3)], [500.0] * 3, [10.0, 8.0, 4.0], {0: 30.0, 2: 0.0, 3: 0.0}, {0: 0.45})
    seen = {}
    def visc(D, H, g):                                                  # shear thinning
        seen["g"] = g.detach().clone()
        return (1.0 + 2.5 * H) * (1.0 + 1.0 / (1.0 + g))
    r = net.solve(visc, PhaseSeparation(), shear_coupled=True)
    assert r["valid"] and float(seen["g"].max() - seen["g"].min()) > 0   # different shear in each vessel
    assert torch.allclose(seen["g"], net.apparent_shear(r["Q"]), rtol=1e-3)


def test_fingerprint_changes_on_permutation_and_buffers(twin):
    ag = copy.deepcopy(twin.agents)
    h0 = agents_fingerprint(ag)
    w = next(p for p in ag[0].parameters() if p.dim() == 2 and p.shape[0] > 1)
    with torch.no_grad():
        w.copy_(w.flip(0))                                              # same sum and same norm
    assert agents_fingerprint(ag) != h0
    ag = copy.deepcopy(twin.agents)
    ag[0].moe.n.add_(0.01)                                              # a buffer (abundances)
    assert agents_fingerprint(ag) != h0
    assert agents_fingerprint(twin.agents, {"k": 2}) != agents_fingerprint(twin.agents, {"k": 5})


def test_episode_hash_order_invariant_and_partial_overlap():
    d = AdvectionDiffusion1D()
    a = d.generate(3, 4, "diffusive", seed=1)
    perm = torch.arange(a["episode"].numel()).flip(0)
    b = {k: v[perm] for k, v in a.items()}
    assert episode_hashes(a) == episode_hashes(b)
    with pytest.raises(ValueError):
        assert_disjoint(a, b)
    partial = {k: v[:2] for k, v in a.items()}                           # same patient, fewer samples
    with pytest.raises(ValueError):
        assert_disjoint(a, partial)


def test_ltt_certificate_bound_to_context_protocol(twin):
    d0 = twin.domain_variant(0)
    ep = d0.generate(1, 6, "diffusive", seed=31)
    ctx2 = {k: v[:2] for k, v in ep.items()}
    q = {k: v[2:] for k, v in ep.items()}
    r0 = twin.predict(q)                                              # no measurements: different protocol
    assert not r0["protocol_matches"] and not r0["accepted"].any()
    assert twin.predict(q, context=ctx2)["protocol_matches"]       # k = 2, as in calibration
    assert not twin.predict({k: v[3:] for k, v in ep.items()},
                               context={k: v[:3] for k, v in ep.items()})["protocol_matches"]
    other = d0.generate(2, 2, "diffusive", seed=32)                        # context from two patients
    with pytest.raises(ValueError):
        twin.predict(q, context=other)


def test_provenance_audit_is_mandatory(twin):
    with pytest.raises(ValueError):
        twin.audit_splits(calib=twin.training_data[0])  # same file for training and calibration
    twin.audit_splits(calib=twin.calibration_data())


def test_incorporate_validates_and_is_transactional(twin, monkeypatch):
    import eho.twin as G
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(4, 4, "diffusive", seed=3)
    A = {k: v[cand["episode"] < 2] for k, v in cand.items()}
    B = {k: v[cand["episode"] >= 2] for k, v in cand.items()}
    with pytest.raises(ValueError):
        g.incorporate([A])                                                # one set for two agents
    with pytest.raises(ValueError):
        g.incorporate([A, B])                                             # different conditions per agent
    before = [p.clone() for p in g.agents[0].parameters()]
    real, calls = G.fit_central, {"n": 0}

    def fails(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("interruption halfway through incorporation")
        return real(*a, **k)
    monkeypatch.setattr(G, "fit_central", fails)
    with pytest.raises(RuntimeError):
        g.incorporate(A)
    assert getattr(g, "_simulations_used", 0) == 0 and (getattr(g, "stopping", None) is None or g.stopping.n == 0)
    assert all(torch.equal(x, y) for x, y in zip(before, g.agents[0].parameters()))   # agent 0 restored
    assert g.history == twin.history and g.calibration_current


def test_execution_and_cost_budgets(twin):
    g = copy.deepcopy(twin)
    g.cfg.active.run_budget = 3
    cand = g.domain_variant(0).generate(4, 4, "diffusive", seed=3)
    with pytest.raises(ValueError):
        g.incorporate(cand)                                               # 4 runs > 3
    g.cfg.active.run_budget, g.cfg.active.cost_budget = None, 10.0
    g.incorporate({k: v[cand["episode"] < 2] for k, v in cand.items()}, cost=10.0)
    assert g.remaining_budget() == 0 and g.propose(cand) == []


def test_deployment_file_has_no_validation_data(twin, tmp_path):
    from eho import Twin
    twin.save(tmp_path / "d.eho")
    state = torch.load(tmp_path / "d.eho", weights_only=True)             # v0.9.6: read without pickle
    assert state["format"].startswith("eho-safe")
    assert not ({"validation", "training_data", "accumulated", "value"} & set(state))
    h = Twin.load(tmp_path / "d.eho")
    ep = h.domain_variant(0).generate(1, 6, "diffusive", seed=31)
    r = h.predict({k: v[2:] for k, v in ep.items()}, context={k: v[:2] for k, v in ep.items()})
    assert r["protocol_matches"] and r["scalars"].shape[0] == 4


def test_cli_train_then_incorporate(tmp_path):
    """Command-line flow: train -> incorporate. Broken in v0.9.4 (deployment was saved)."""
    import yaml
    from eho.__main__ import main
    from eho import Twin
    cfg = copy.deepcopy(CFG); cfg["colony"] = {"n_agents": 2}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    main(["train", str(tmp_path / "c.yaml"), "-o", str(tmp_path / "m.eho")])
    new_data = AdvectionDiffusion1D().generate(2, 4, "diffusive", seed=77)
    torch.save(new_data, tmp_path / "n.pt")
    with pytest.raises(SystemExit, match="allow-pickle"):                       # unauthorized pickle: v0.10.4,
        main(["incorporate", str(tmp_path / "m.eho"), str(tmp_path / "n.pt")])          # message instead of traceback
    main(["incorporate", str(tmp_path / "m.eho"), str(tmp_path / "n.pt"), "-o", str(tmp_path / "m2.eho"), "--deployment",
          "--allow-pickle"])
    g = Twin.load(tmp_path / "m2.eho")
    assert g._simulations_used == 2 and g.deployment_only and g.validation is None
