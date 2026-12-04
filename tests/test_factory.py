"""v0.6: model factory (configuration, domain registry, Twin, persistence, CLI)."""
import os
import subprocess
import sys

import pytest
import torch

from eho import Twin, Config
from eho.domains import create_domain, available_domains, Blood
from eho.active import InspectionValue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MINI = {"name": "mini", "domain": {"name": "advdiff1d", "regimes": ["diffusive", "advective"],
                                      "episodes_per_regime": 6, "validation_episodes": 3},
        "colony": {"n_agents": 2}, "training": {"epochs": 2, "device": "cpu"}}


@pytest.fixture(scope="module")
def twin():
    torch.manual_seed(0)
    return Twin.from_config(MINI).train(verbose=False)


def test_registry_and_creation():
    assert {"blood", "advdiff1d"} <= set(available_domains())
    d = create_domain("blood", H_range=(0.55, 0.7))
    assert isinstance(d, Blood) and d.H_range == (0.55, 0.7)
    d2 = create_domain("eho.domains.advdiff1d:AdvectionDiffusion1D", k_min=4)
    assert d2.k_min == 4
    with pytest.raises(KeyError):
        create_domain("missing")


def test_config_round_trip(tmp_path):
    cfg = Config.from_dict(MINI)
    for ext in ("yaml", "json"):
        p = tmp_path / f"c.{ext}"
        cfg.save(p)
        assert Config.from_file(p).a_dict() == cfg.a_dict()
    with pytest.raises(KeyError):
        Config.from_dict({"model": {"magic_layers": 3}})
    for f in ("blood.yaml", "advdiff1d.yaml"):
        Config.from_file(os.path.join(ROOT, "configs", f))


def test_twin_predicts_proposes_and_persists(twin, tmp_path):
    d = twin.domains[0]
    cand = d.generate(3, 8, "diffusive", 5)
    r = twin.predict(subset3(cand, slice(0, 3)), subset3(cand, slice(3, 6)))
    assert r["scalars"].shape == (3, 2) and r["accepted"].dtype == torch.bool
    chosen = twin.propose(cand)
    assert len(chosen) <= twin.cfg.active.budget
    path = twin.save(tmp_path / "m.eho")
    g2 = Twin.load(path, "cpu")
    q = subset3(cand, slice(0, 4))
    for a, b in zip(twin.agents, g2.agents):
        assert torch.allclose(a(q)["scalars"], b(q)["scalars"], atol=1e-6)
    assert g2.training_data is None             # the data do not travel inside the model


def subset3(ds, sl):
    return {k: v[sl] for k, v in ds.items()}


def test_incorporate_records_error_before_learning(twin):
    import copy
    g = copy.deepcopy(twin)
    new_data = g.domain_variant(0, k_min=4).generate(2, 8, "diffusive", 9)
    g.incorporate(new_data)
    ds, s, w = g.value.err.records[-1]
    assert s.shape == (2, 16) and w == 1.0
    V, eps, parts = g.value.episode_values(new_data)
    assert set(parts) == {"novelty", "error", "inspected"} and (V >= parts["novelty"] - 1e-6).all()


def test_inspection_value_rises_near_high_errors(twin):
    iv = InspectionValue(twin.agents, k=2)
    known = twin.domains[0].generate(3, 8, "diffusive", 21)
    iv.fit(known)
    assert float(iv.values(known).max()) == 0.0              # no records: no error value
    bad = twin.domain_variant(0, k_min=4).generate(2, 8, "advective", 22)
    s = iv.register(bad)
    v_bad = iv.values(bad).mean()
    # artificial record of very low error on the known data: its value must stay close to 0
    iv.records.append(([known] * 2, torch.zeros(2, known["episode"].numel()), 1.0))
    v_with = iv.values(known)
    assert 0.0 <= float(v_bad) <= 1.0 and s.shape == (2, 16)
    assert float(v_with.mean()) < 0.5


def test_cli_new_domain_and_train(tmp_path):
    env = {**os.environ, "PYTHONPATH": ROOT}
    run = lambda *a: subprocess.run([sys.executable, "-m", "eho", *a], cwd=tmp_path, env=env,
                                    capture_output=True, text=True, check=True)
    run("new-domain", "test_x")
    cfg = (tmp_path / "configs" / "test_x.yaml").read_text()
    cfg = cfg.replace("n_agents: 4", "n_agents: 2").replace("epochs: 30", "epochs: 1") \
             .replace("episodes_per_regime: 40", "episodes_per_regime: 4")
    (tmp_path / "configs" / "test_x.yaml").write_text(cfg)
    out = run("train", "configs/test_x.yaml", "-o", "m.eho", "--device", "cpu")
    assert (tmp_path / "m.eho").exists(), out.stderr
    info = run("info", "m.eho", "--allow-pickle")      # own checkpoint (v0.9.7)
    assert "test_x" in info.stdout
