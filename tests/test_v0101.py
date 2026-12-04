"""Tests for v0.10.1: defects found in the audit of 2 December 2026."""
import copy
import importlib.util
import os
import pathlib

import pytest
import torch

CFG = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive", "advective"], "episodes_per_regime": 10,
                                  "samples_per_episode": 8, "validation_episodes": 4, "calibration_episodes": 40},
       "model": {"d": 24, "n_slices": 4}, "colony": {"n_agents": 2},
       "training": {"epochs": 3, "device": "cpu"},
       "active": {"budget": 4, "finetune_epochs": 1, "replay": 4, "gain": "measured", "total_budget": None}}


@pytest.fixture(scope="module")
def twin():
    from eho import Twin
    g = Twin.from_config(CFG).train(verbose=False)
    g.fit_bayesian_memory(r=3, steps=40)
    return g


def test_measured_gain_reference_is_random_and_sees_current_round(twin, monkeypatch):
    g = copy.deepcopy(twin)
    cand = g.domain_variant(0).generate(8, 8, "mixed", seed=3)
    seen = []
    real = type(g)._reference_risk

    def spy(self, scale):
        seen.append(sum(d["episode"].unique().numel() for d in getattr(self, "_reference", [])))
        return real(self, scale)
    monkeypatch.setattr(type(g), "_reference_risk", spy)
    g.incorporate(cand)
    assert seen == [2, 2]                    # "before" and "after" are measured with the 2 held out in THIS round
    held_out = set(g._reference[0]["episode"].unique().tolist())
    g2 = copy.deepcopy(twin); g2.incorporate(cand)
    assert held_out == set(g2._reference[0]["episode"].unique().tolist())      # reproducible
    # they are not always "the two with the highest identifier": over three consecutive rounds the position changes
    positions = set()
    for r in range(3):
        batch = g2.domain_variant(0).generate(8, 8, "mixed", seed=40 + r)
        g2.incorporate(batch)
        orig = batch["episode"].unique().tolist()
        ref = g2._reference[-1]
        mask = torch.stack([(batch["points"] == ref["points"][i]).flatten(1).all(1) for i in range(ref["points"].shape[0])]).any(0)
        positions |= set(batch["episode"][mask].unique().tolist())
    assert positions - {6, 7}


def test_predict_bayes_validates_context_like_predict(twin):
    d0 = twin.domain_variant(0)
    a, b = d0.generate(1, 8, "mixed", seed=5), d0.generate(1, 8, "mixed", seed=6)
    b["episode"] = b["episode"] + 9
    with pytest.raises(ValueError):
        twin.predict_bayes({k: v[2:] for k, v in a.items()}, {k: v[:2] for k, v in b.items()})
    with pytest.raises(ValueError):
        twin.predict_bayes({k: v[:4] for k, v in a.items()}, {k: v[:2] for k, v in a.items()})
    twin.predict_bayes({k: v[2:] for k, v in a.items()}, {k: v[:2] for k, v in a.items()})


def test_bayesian_memory_survives_save_and_load(twin, tmp_path):
    from eho import Twin
    ep = twin.domain_variant(0).generate(1, 8, "mixed", seed=5)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    r = twin.predict_bayes(q, c)
    for mode, pickle in (("deployment", False), ("resume", True)):
        twin.save(tmp_path / f"{mode}.eho", mode=mode)
        h = Twin.load(tmp_path / f"{mode}.eho", allow_pickle=pickle)
        r2 = h.predict_bayes(q, c)
        assert torch.allclose(r["scalars"], r2["scalars"], atol=1e-6) and torch.allclose(r["std"], r2["std"], atol=1e-6)


def test_provenance_and_definitive_runs(monkeypatch, tmp_path):
    from eho.provenance import provenance, results_dir
    from eho.preregistration import load
    p = provenance()
    assert {"version", "commit", "preregistration", "torch", "python", "date_utc"} <= set(p) and len(p["preregistration"]["fingerprint"]) == 64
    monkeypatch.setenv("EHO_RESULTS", str(tmp_path / "campaign"))
    assert results_dir() == str(tmp_path / "campaign") and (tmp_path / "campaign").is_dir()
    if not load()["confirmed"]:
        monkeypatch.setenv("EHO_DEFINITIVE", "1")
        with pytest.raises(RuntimeError):
            provenance()                                  # without a confirmed preregistration there is no definitive run


def test_grid_covers_experiments_and_writes_per_campaign():
    spec = importlib.util.spec_from_file_location("grid", "experiments/grid.py")
    grid = importlib.util.module_from_spec(spec); spec.loader.exec_module(grid)
    assert {"novelty", "few_shot", "budget", "stopping", "abstention", "bayes_memory"} <= set(grid.EXPERIMENTS)
    for script, template, *_ in grid.EXPERIMENTS.values():
        source = pathlib.Path("experiments", script).read_text()
        assert "results_dir()" in source and 'f"results/' not in source and 'provenance()' in source


def test_results_history_is_complete():
    txt = pathlib.Path("RESULTS.md").read_text()
    for v in ("v0.1 ", "v0.4", "v0.7", "v0.9.1", "v0.9.4", "v0.9.5", "v0.9.6", "v0.9.7", "v0.10"):
        assert f"# Results {v}" in txt, v               # it had been truncated between v0.9.5 and v0.10.0
