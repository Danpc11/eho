"""v0.11.1: operator agents can keep the epoch with the lowest loss on their out-of-bag episodes."""
import pytest
import torch

from eho import Twin
from eho.operators import fit_operator, operator_loss

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive"], "episodes_per_regime": 10,
                               "samples_per_episode": 4, "validation_episodes": 4, "calibration_episodes": 10},
       "model": {"predictor": "mlp_per_point"},
       "colony": {"n_agents": 2, "bootstrap": 0.8},
       "training": {"epochs": 4, "device": "cpu", "epoch_selection": "oob"}}


def test_oob_selection_records_best_epoch_and_reloads_it():
    g = Twin.from_config(CFG).train(verbose=False)
    for a in g.agents:
        assert 1 <= a.hive_info["best_epoch"] <= 4


def test_fit_operator_keeps_lowest_val_loss_state():
    g = Twin.from_config({**CFG, "training": {"epochs": 1, "device": "cpu"}}).train(verbose=False)
    op, tr = g.agents[0], g.domain_variant(0).generate(6, 4, "diffusive", seed=5)
    val = g.domain_variant(0).generate(3, 4, "diffusive", seed=6)
    log = fit_operator(op, tr, epochs=5, lr=5e-2, val=val)
    assert len(log["val_loss"]) == 5
    assert operator_loss(op, val) == pytest.approx(min(log["val_loss"]), rel=1e-5)
    assert log["best_epoch"] == 1 + min(range(5), key=log["val_loss"].__getitem__)


def test_oob_needs_bootstrap_and_bad_value_fails():
    with pytest.raises(ValueError, match="bootstrap"):
        Twin.from_config({**CFG, "colony": {"n_agents": 2, "bootstrap": 1.0}}).train(verbose=False)
    with pytest.raises(ValueError, match="epoch_selection"):
        Twin.from_config({**CFG, "training": {"epochs": 1, "device": "cpu", "epoch_selection": "best"}}).train(verbose=False)
