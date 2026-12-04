"""Tests for v0.8: foraging, colony with urgency, sentinel, arbiter and Chesson."""
import math

import torch

from eho.foraging import StoppingRule
from eho.colony import BeeColony, urgency_sigma
from eho.sentinel import Sentinel
from eho.mixture import FastSlowArbiter


def test_stopping_rule_does_not_stop_cold_and_stops_with_diminishing_returns():
    r = StoppingRule(tau=4, giving_up=2, n_min=4)
    assert r.resume()
    r.register([3.0, 2.5, 2.0])                    # learns a lot: continues
    assert r.resume()
    for _ in range(4):
        r.register([1.0, 1.05, 0.9, 1.0])           # already predicts like the known data: nothing to learn
    assert not r.resume() and r.stopping
    assert not r.resume()                         # once stopped, it does not reopen


def test_stopping_rule_patient_if_every_simulation_teaches():
    r = StoppingRule(tau=4, giving_up=2, n_min=2)
    for _ in range(6):
        r.register([2.0, 2.2])
        assert r.resume()


def test_urgency_and_minimum_discovery():
    assert urgency_sigma(0, 10) < urgency_sigma(5, 10) < urgency_sigma(10, 10)
    V = torch.full((4, 3), 0.02)                     # everything is worth little: without a floor, nobody commits
    off = BeeColony(quorum=0.3, t_max=20, seed=0).decide(V)
    on = BeeColony(quorum=0.3, t_max=20, seed=0, gamma_min=0.5).decide(V)
    assert float(on.support.sum()) > float(off.support.sum())


class _Fake:
    def __init__(self, cal):
        self.cal = cal


def test_conformal_martingale_controls_false_alarms():
    torch.manual_seed(0)
    c = Sentinel([], torch.ones(1), alpha=0.05)
    c.cal = torch.randn(2000).abs().sort().values
    false = sum(c.alarm(torch.randn(40).abs()) is not None for _ in range(300))
    assert false / 300 <= 0.05 + 0.03                 # Ville: ≤ α (plus slack for 300 repetitions)
    detect = sum(c.alarm(3 * torch.randn(40).abs()) is not None for _ in range(100))
    assert detect / 100 > 0.9


def test_arbiter_weights_the_best():
    Y = torch.randn(200, 2)
    T = torch.zeros(200, 4, 1)
    good, bad = Y + 0.1 * torch.randn(200, 2), Y + 1.0 * torch.randn(200, 2)
    a = FastSlowArbiter().fit((good, T, Y, T), (bad, T))
    assert (a.a_s > 0.9).all()
    S, _ = a.combine((good, T), (bad, T))
    assert ((S - Y) ** 2).mean() <= ((good - Y) ** 2).mean() * 1.05


def test_twin_v08_mvt_and_chesson():
    from eho import Twin
    from eho.ecology import chesson_diagnostic
    cfg = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 8,
                                      "samples_per_episode": 4, "validation_episodes": 4},
           "model": {"d": 24, "n_slices": 4, "succession": 1},
           "colony": {"n_agents": 2},
           "training": {"epochs": 2, "device": "cpu"},
           "active": {"stopping": "mvt", "budget": 2, "finetune_epochs": 1, "replay": 4}}
    g = Twin.from_config(cfg).train(verbose=False)
    cand = g.domain_variant(0).generate(6, 4, "diffusive", seed=3)
    chosen = g.propose(cand)
    assert 1 <= len(chosen) <= 2                     # when cold, the rule does not allow stopping
    ids = torch.tensor([e["episode"] for e in chosen])
    g.incorporate(cand_sub := {k: v[torch.isin(cand["episode"], ids)] for k, v in cand.items()})
    assert g.stopping.n == len(chosen)
    d = chesson_diagnostic(g.agents[0], g.validation)
    assert d["species"] >= 1
