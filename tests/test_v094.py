"""Regression tests from the second external audit (v0.9.4)."""
import copy

import pytest
import torch

from eho.colony import BeeColony, ColonyPredictor, colony_predict, ltt_threshold, ltt_grid
from eho.sentinel import Sentinel
from eho.domains import assert_disjoint, concat
from eho.network import MicrovascularNetwork, PhaseSeparation
from eho.train_central import load_flexible

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 8,
                                  "samples_per_episode": 4, "validation_episodes": 4, "calibration_episodes": 30},
       "model": {"d": 24, "n_slices": 4}, "colony": {"n_agents": 2},
       "training": {"epochs": 2, "device": "cpu"},
       "active": {"budget": 2, "finetune_epochs": 1, "replay": 4, "total_budget": 6}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    return Twin.from_config(CFG).train(verbose=False)


def test_calibrated_colony_selects_winner():
    # 3 agents agree on 0 and one dissents at 10: the mean is 2.5, the winner is ~0
    P = torch.tensor([[[0.0]], [[0.1]], [[-0.1]], [[10.0]]])
    scale = torch.ones(1)
    mean, _, _ = colony_predict(P, scale, BeeColony(quorum=1.01), mode="mean")
    gain, acc, sup = colony_predict(P, scale, BeeColony(quorum=1.01), mode="winner")
    assert abs(float(mean) - 2.5) < 1e-6 and abs(float(gain)) < 0.2
    assert not bool(acc[0]) and float(sup) > 0                      # winner and quorum are different things
    pr = ColonyPredictor(scale, mode="winner").fit(P.expand(-1, 5, -1), torch.zeros(5, 1), target_coverage=0.8)
    assert abs(float(pr.predict(P)[0])) < 0.2


def test_uncertified_ltt_rejects_unseen_support():
    thr, info = ltt_threshold(torch.tensor([0.2, 0.3]), torch.tensor([True, True]), 0.1, 0.1,
                              grid=ltt_grid(torch.rand(50), 100, 0.1, 0.1))
    assert thr == float("inf") and not info["certificate"]
    pr = ColonyPredictor(torch.ones(1))
    pr.method, pr.ltt_info, pr.threshold = "ltt", info, 0.0          # even if the threshold were 0
    _, ok, _ = pr.predict(torch.zeros(3, 4, 1))
    assert not ok.any()
    with pytest.raises(ValueError):
        ltt_threshold(torch.rand(10), torch.zeros(10, dtype=torch.bool))   # without a grid there is no longer "LTT"


def test_query_order_invariance():
    V = torch.tensor([[0.9, 0.2], [0.8, 0.3], [0.7, 0.4]])
    col = BeeColony(quorum=1.01, seed=3)
    a = col.decide(V).support.clone()
    col.decide(torch.rand(3, 4)); col.decide(torch.rand(3, 2))       # other queries in between
    assert torch.equal(a, col.decide(V).support)


def test_stale_calibration_rejects(twin):
    g = copy.deepcopy(twin)
    q = g.domain_variant(0).generate(2, 4, "diffusive", seed=9)
    g.calibration_current = False
    assert not g.predict(q)["accepted"].any()
    assert g.evaluate_collective(q)["coverage"] == 0.0


def test_evaluate_collective_prediction(twin):
    q = twin.domain_variant(0).generate(4, 4, "diffusive", seed=11)
    r = twin.evaluate_collective(q)
    assert set(r) >= {"MAE_agents", "MAE_ensemble", "MAE_colony", "MAE_accepted", "coverage", "selective_risk"}
    assert r["MAE_ensemble"] <= r["MAE_agents"] + 1e-9             # triangle inequality


def test_budget_all_modes(twin):
    for mode in ("mvt", "quorum"):
        g = copy.deepcopy(twin)
        g.cfg.active.stopping = mode
        cand = g.domain_variant(0).generate(8, 4, "diffusive", seed=3)
        g._simulations_used = 5                                    # total = 6: 1 left
        assert len(g.propose(cand, budget=4)) <= 1
        with pytest.raises(ValueError):
            g.incorporate({k: v[cand["episode"] < 3] for k, v in cand.items()})
    g = copy.deepcopy(twin)
    g.cfg.active.use_error, g.stopping = False, None
    with pytest.raises(ValueError):
        g._rule()                                                    # mvt without inspection error


def test_resume_training_equivalence(twin, tmp_path):
    from eho import Twin
    cand = twin.domain_variant(0).generate(4, 4, "diffusive", seed=3)
    A = {k: v[cand["episode"] < 2] for k, v in cand.items()}
    B = {k: v[cand["episode"] >= 2] for k, v in cand.items()}
    q = twin.domain_variant(0).generate(2, 4, "diffusive", seed=21)
    g1 = copy.deepcopy(twin); g1.incorporate(A); g1.incorporate(B)
    g2 = copy.deepcopy(twin); g2.incorporate(A)
    g2.save(tmp_path / "c.eho", mode="resume")
    g2 = Twin.load(tmp_path / "c.eho", allow_pickle=True); g2.incorporate(B)
    assert torch.allclose(g1.predict(q)["per_agent"], g2.predict(q)["per_agent"], atol=1e-5)
    assert g1._runs == g2._runs == 4
    g3 = copy.deepcopy(twin); g3.save(tmp_path / "d.eho")        # deployment
    with pytest.raises(RuntimeError):
        Twin.load(tmp_path / "d.eho").incorporate(A)


def test_config_architecture_respected(twin):
    ds = [a.hive_info["d"] for a in twin.agents]
    assert all(16 <= d <= 32 for d in ds)                              # base 24 ± 8, not the default 40-56


def test_frozen_ecology(twin):
    g = copy.deepcopy(twin)
    g.cfg.active.ecology_in_finetune = False
    before = [a.moe.n.clone() for a in g.agents]
    cand = g.domain_variant(0).generate(2, 4, "diffusive", seed=5)
    g.incorporate(cand)
    assert all(torch.equal(x, a.moe.n) for x, a in zip(before, g.agents))


def test_missing_checkpoint_parameter(twin):
    m = twin.agents[0]
    st = {k: v for k, v in m.state_dict().items()}
    drop = next(k for k in st if k.startswith("moe.") and st[k].dim() > 1)
    st.pop(drop)
    with pytest.raises(RuntimeError):
        load_flexible(copy.deepcopy(m), st)


def test_conformal_fixed_score_and_protocol(twin):
    d0 = twin.domain_variant(0)
    calib = concat(*[d0.generate(1, 4, "diffusive", 50_000 + i) for i in range(30)])
    cen = Sentinel(twin.agents, twin.scale, alpha=0.1).fit(calib, probe={"n": 3})
    assert cen.cal_ep.numel() == 20                                    # 10 patients fix s0, 20 calibrate
    new_data = concat(*[d0.generate(1, 4, "diffusive", 60_000 + i) for i in range(6)])
    p, _ = cen.patient_pvalues(new_data)
    assert ((p > 0) & (p <= 1)).all()
    g = copy.deepcopy(twin)                                          # different agents: stale calibration
    cen.agents = g.agents
    with torch.no_grad():
        next(g.agents[0].parameters()).add_(0.01)
    with pytest.raises(RuntimeError):
        cen.patient_pvalues(new_data)


def test_seed_dataset_overlap(twin):
    d0 = twin.domain_variant(0)
    a = d0.generate(4, 4, "diffusive", seed=1)
    with pytest.raises(ValueError):
        assert_disjoint(a, d0.generate(4, 4, "diffusive", seed=1))
    assert_disjoint(a, d0.generate(4, 4, "diffusive", seed=2))
    assert_disjoint(twin.validation, twin.evolution, "validation and evolution")


def test_network_residuals_and_validation():
    net = MicrovascularNetwork(4, [(0, 1), (1, 2), (1, 3)], [500.0] * 3, [10.0, 8.0, 3.0], {0: 30.0, 2: 0.0, 3: 0.0}, {0: 0.6})
    r = net.solve(lambda D, H: 1.0 + 2.5 * H, PhaseSeparation())
    assert r["valid"] and r["constitutive_residual"] < 1e-5 and r["rbc_identity"] < 1e-10
    assert not net.solve(lambda D, H: 1.0 + 2.5 * H, PhaseSeparation(), iters=1)["valid"]
    with pytest.raises(ValueError):
        MicrovascularNetwork(2, [(0, 1)], [100.0], [-5.0], {0: 1.0, 1: 0.0}, {0: 0.4})
    with pytest.raises(ValueError):
        MicrovascularNetwork(2, [(0, 1)], [100.0], [5.0], {0: 1.0, 1: 0.0}, {0: 0.99})


def test_network_phase_gradient():
    """With the hematocrit constraint active, the automatic differentiation gradient matches
    finite differences (the bounds are no longer detached from the graph)."""
    class Extreme(torch.nn.Module):
        def forward(self, FQ, Da, Db, Df, Hf, theta=None):
            return torch.full_like(FQ, 0.001)

    def run(D):
        net = MicrovascularNetwork(4, [(0, 1), (1, 2), (1, 3)], [500.0] * 3, [10.0, 8.0, 3.0],
                                   {0: 30.0, 2: 0.0, 3: 0.0}, {0: 0.6})
        net.D = D
        return net.solve(lambda D_, H: 1.0 + 2.5 * H, Extreme(), tol=1e-12, iters=300)["H"]

    D = torch.tensor([10.0, 8.0, 3.0], dtype=torch.float64, requires_grad=True)
    H = run(D)
    assert abs(float(H[2]) - 0.95) < 1e-6                                # the constraint is active
    g, = torch.autograd.grad(H[1], D)
    for i in (1, 2):
        e = torch.zeros(3, dtype=torch.float64); e[i] = 1e-4
        fd = float((run((D + e).detach())[1] - run((D - e).detach())[1]) / 2e-4)
        assert abs(float(g[i]) - fd) < 1e-6
