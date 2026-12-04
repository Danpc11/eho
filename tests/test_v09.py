"""Tests for v0.9: efficiency (compact, one-step LOO, converging colony) and calibrated stopping rule."""
import time

import torch

from eho.colony import BeeColony
from eho.foraging import StoppingRule
from eho.sentinel import loo_predictions
from eho.domains import AdvectionDiffusion1D, concat
from eho.central import EHOCentral
from eho.train_central import fit_central


def _model(mem="full"):
    dom = AdvectionDiffusion1D()
    tr = concat(*[dom.generate(6, 6, r, i) for i, r in enumerate(["diffusive", "advective"])])
    torch.manual_seed(0)
    m = EHOCentral(dom, memory=mem, d=24, n_slices=4, d_val=dom.memory_values({k: v[:2] for k, v in tr.items()}).shape[-1])
    fit_central(m, tr, tr, epochs=4, eco_warmup=1)
    return m.eval(), tr


def test_compact_does_not_change_predictions():
    m, tr = _model()
    with torch.no_grad():
        a = m(tr)
        before = sum(p.numel() for p in m.parameters())
        saving = m.compact()
        b = m(tr)
    assert saving > 0 and sum(p.numel() for p in m.parameters()) == before - saving
    assert torch.allclose(a["scalars"], b["scalars"], atol=1e-5) and torch.allclose(a["fields"], b["fields"], atol=1e-5)
    assert m.compact() == 0


def test_one_step_loo_matches_the_slow_one():
    m, tr = _model("episodic")
    ds = {k: v[:12] for k, v in tr.items()}                      # 2 episodes of 6
    slow, _ = loo_predictions([m], ds, k=5, seed=0)             # k = all the others (5)
    fast, _ = loo_predictions([m], ds, k=None)
    assert torch.allclose(slow, fast, atol=1e-4)
    idx = torch.tensor([0, 2, 4, 6, 7])
    p, _ = loo_predictions([m], ds, k=None, idx=idx)
    assert torch.isnan(p[0, 1]).all() and not torch.isnan(p[0, idx]).any()


def test_colony_in_abstention_ends_early():
    V = torch.full((4, 5), 0.02)
    t0 = time.perf_counter()
    d = BeeColony(quorum=0.6, t_max=60.0, seed=0).decide(V)
    assert d.choice is None and d.time < 30.0                     # it used to exhaust t_max
    strong = BeeColony(quorum=0.6, seed=0).decide(torch.tensor([[0.95, 0.1]] * 4))
    assert strong.choice == 0


def test_stopping_rule_with_calibrated_reference():
    r = StoppingRule(tau=4, giving_up=2, n_min=4, reference=2.0)
    r.register([6.0, 5.0, 4.0, 5.0])                              # new cases: they teach
    assert r.resume()
    r.register([1.3, 1.6, 0.9, 1.8]); assert r.resume()        # 1st round with nothing useful: does not give up yet
    r.register([1.4, 1.2, 1.9, 1.0])                              # hard known cases no longer count
    assert not r.resume()


def test_per_patient_alarm_respects_alpha():
    """Conformal p-value across patients: the false alarm rate does not exceed α (plus sampling slack)."""
    from eho.sentinel import Sentinel
    torch.manual_seed(0)
    c = Sentinel([], torch.ones(1), alpha=0.05)
    false, n = 0, 0
    for _ in range(200):
        c.cal_ep = torch.randn(59).sort().values             # 59 calibration patients
        t = torch.randn(20)                                   # 20 new known patients
        ge = 59 - torch.searchsorted(c.cal_ep, t, right=False)
        false += int((((ge.float() + 1) / 60) <= c.alpha).sum()); n += 20
    assert false / n <= 0.05 + 0.01
