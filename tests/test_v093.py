"""Regression tests from the external audit (v0.9.3)."""
import pytest
import torch

from eho.foraging import StoppingRule
from eho.colony import ColonyPredictor, ltt_threshold, ltt_grid
from eho.network import MicrovascularNetwork, PhaseSeparation
from eho.train_central import load_flexible, fit_central
from eho.domains import AdvectionDiffusion1D, concat
from eho.central import EHOCentral

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 8,
                                  "samples_per_episode": 4, "validation_episodes": 4, "calibration_episodes": 30},
       "model": {"d": 24, "n_slices": 4}, "colony": {"n_agents": 2},
       "training": {"epochs": 2, "device": "cpu"},
       "active": {"budget": 2, "finetune_epochs": 1, "replay": 4, "total_budget": 3}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    return Twin.from_config(CFG).train(verbose=False)


def test_stop_zero_gain():
    r = StoppingRule(reference=1.0, n_min=4, giving_up=2)
    r.register([0.5, 0.5])
    r.register([0.5, 0.5])
    assert r.resume() is False


def test_stop_batch_permutation():
    a, b = StoppingRule(beta=0.5), StoppingRule(beta=0.5)
    a.register([2.0, 2.0, 1.0, 1.0])
    b.register([1.0, 1.0, 2.0, 2.0])
    assert a.marginal == b.marginal and a.resume() == b.resume()


def test_stop_validates_inputs():
    with pytest.raises(ValueError):
        StoppingRule(reference=0.0)
    with pytest.raises(ValueError):
        StoppingRule().register([float("nan")])


def test_zero_and_total_budget(twin):
    import copy
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(6, 4, "diffusive", seed=3)
    assert g.propose(cand, budget=0) == []
    with pytest.raises(ValueError):
        g.propose(cand, budget=-1)
    g._simulations_used = 2                         # total_budget = 3: only 1 left
    assert len(g.propose(cand, budget=2)) <= 1
    g._simulations_used = 3
    assert g.propose(cand, budget=2) == []


def test_resume_campaign_and_recalibrate(twin, tmp_path):
    import copy
    from eho import Twin
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(4, 4, "diffusive", seed=3)
    threshold0 = g.predictor.threshold
    old = g.predictor
    g.incorporate({k: v[cand["episode"] < 2] for k, v in cand.items()})
    assert g.predictor is not old and g.calibration_current      # recalibrated with the new agents
    g.save(tmp_path / "m.eho")
    h = Twin.load(tmp_path / "m.eho")
    assert h._simulations_used == g._simulations_used == 2
    assert h.stopping is not None and h.stopping.gains == g.stopping.gains
    assert h.stopping.rounds_without_useful == g.stopping.rounds_without_useful


def test_field_weights_follow_scalar_decision(twin):
    q = twin.domain_variant(0).generate(2, 4, "diffusive", seed=9)
    r = twin.predict(q)
    W = r["field_weights"]
    assert torch.allclose(W.sum(0), torch.ones(W.shape[1]), atol=1e-5)
    assert torch.allclose(W[:, ~r["accepted"]], torch.full_like(W[:, ~r["accepted"]], 1.0 / W.shape[0]))
    assert r["fields"].shape[0] == q["episode"].numel()


def test_ltt_requires_independent_calibration():
    P, Y = torch.randn(3, 40, 2), torch.randn(40, 2)
    with pytest.raises(ValueError):
        ColonyPredictor(torch.ones(2)).fit(P, Y, method="ltt")


def test_ltt_no_certified_threshold_abstains():
    s = torch.rand(100)
    thr, info = ltt_threshold(s, torch.ones(100, dtype=torch.bool), 0.1, 0.1, grid=ltt_grid(torch.rand(100), 100, 0.1, 0.1))
    assert not info["certificate"] and (s >= thr).sum() == 0
    assert ltt_grid(torch.rand(50), 10, 0.1, 0.1) == []             # too few patients: nothing certifiable


def test_ltt_grid_controls_risk():
    g, viol = torch.Generator().manual_seed(0), 0
    for _ in range(100):
        ref, s = torch.rand(300, generator=g), torch.rand(400, generator=g)
        fail = torch.rand(400, generator=g) < 0.4 * (1 - s) ** 2
        thr, info = ltt_threshold(s, fail, 0.1, 0.1, grid=ltt_grid(ref, 400, 0.1, 0.1))
        s2 = torch.rand(20000, generator=g)
        f2 = torch.rand(20000, generator=g) < 0.4 * (1 - s2) ** 2
        acc = s2 >= thr
        viol += int(acc.any() and f2[acc].float().mean() > 0.1)
    assert viol / 100 <= 0.1 + 0.05 and info["certificate"]


def _network(q_ratio_diam=(8.0, 3.0), H_in=0.6):
    # bifurcation: 0 -> 1, 1 -> 2 (wide), 1 -> 3 (narrow)
    return MicrovascularNetwork(4, [(0, 1), (1, 2), (1, 3)], [500.0, 500.0, 500.0], [10.0, *q_ratio_diam],
                        {0: 30.0, 2: 0.0, 3: 0.0}, {0: H_in})


def test_rbc_flux_consistency_and_bound():
    class Extreme(torch.nn.Module):                      # sends almost all red cells to the narrow branch
        def forward(self, FQ, Da, Db, Df, Hf, theta=None):
            return torch.full_like(FQ, 0.001)
    res = _network().solve(lambda D, H: 1.0 + 2.5 * H, Extreme())
    assert res["rbc_identity"] < 1e-12                  # Q_rbc = H Q exactly
    assert float(res["H"].max()) <= 0.95 + 1e-9          # no clipping afterwards: the fraction already respects it
    assert res["rbc_residual"].abs().max() < 1e-9 * res["rbc_flux"].abs().max()


def test_zero_flow_and_convergence_flags():
    net = MicrovascularNetwork(4, [(0, 1), (1, 2), (1, 3)], [500.0] * 3, [10.0, 8.0, 8.0], {0: 0.0, 2: 0.0, 3: 0.0}, {0: 0.45})
    res = net.solve(lambda D, H: 1.0 + 2.5 * H, PhaseSeparation())       # no pressure gradient
    assert torch.isfinite(res["H"]).all() and torch.isfinite(res["rbc_flux"]).all()
    res = _network().solve(lambda D, H: 1.0 + 2.5 * H, PhaseSeparation(), iters=1)
    assert res["converged"] is False and res["iterations"] == 1
    assert _network().solve(lambda D, H: 1.0 + 2.5 * H, PhaseSeparation())["converged"] is True


def test_flexible_load_equivalence_and_strictness():
    dom = AdvectionDiffusion1D()
    tr = concat(*[dom.generate(6, 6, r, i) for i, r in enumerate(["diffusive", "advective"])])
    torch.manual_seed(0)
    m = EHOCentral(dom, memory="none", d=24, n_slices=4)
    fit_central(m, tr, tr, epochs=2, eco_warmup=1)
    m.eval()
    n = load_flexible(EHOCentral(dom, memory="none", d=24, n_slices=4), m.state_dict()).eval()
    assert all(k.startswith(("novelty_map.", "memory.mpc.")) for k in n.keys_omitted)
    with torch.no_grad():
        assert torch.allclose(m(tr)["scalars"], n(tr)["scalars"], atol=1e-5)   # same prediction
    with pytest.raises(RuntimeError):                                          # different architecture: not silently
        load_flexible(EHOCentral(dom, memory="none", d=32, n_slices=4), m.state_dict())
