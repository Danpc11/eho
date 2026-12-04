"""Tests for v0.10.2: operator baselines, core ablation and non-inferiority statistics."""
import importlib.util
import json
import pathlib

import pytest
import torch

from eho.domains import create_domain, concat
from eho.central import EHOCentral
from eho.hopfield import AttentionCore, IdentityCore, EnergyHopfieldCore
from eho.operators import OPERATORS, create_operator, fit_operator, n_parameters
from eho.train_central import fit_central, evaluate_fewshot
from eho.baselines import finetune_fewshot

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def data():
    dom = create_domain("burgers1d")
    tr = concat(dom.generate(6, 6, "viscous", 0), dom.generate(6, 6, "low_viscosity", 1))
    return dom, tr, dom.generate(4, 6, "intermediate", 2)


def test_cores_share_interface():
    z = torch.randn(3, 5, 24)
    for core in (AttentionCore(24, steps=2), AttentionCore(24, steps=3, shared=True), IdentityCore(24),
                 EnergyHopfieldCore(24, d_head=8, n_patterns=8, steps=2).eval()):
        out, E = core(z, return_energy=True)
        assert out.shape == z.shape and core(z).shape == z.shape
        assert core.norm(out).shape == z.shape
        assert (E is None) != isinstance(core, EnergyHopfieldCore)
    assert len(AttentionCore(24, steps=3, shared=True).att) == 1
    assert torch.equal(IdentityCore(24)(z), z)


@pytest.mark.parametrize("core", ["attention", "shared_attention", "none"])
def test_central_trains_and_reads_context_with_any_core(data, core):
    dom, tr, te = data
    torch.manual_seed(0)
    m = EHOCentral(dom, d=24, n_slices=4, core=core, d_val=int(dom.memory_values(tr).shape[-1]))
    log = fit_central(m, tr, te, epochs=2)
    assert all(torch.isfinite(torch.tensor(log["loss"])))
    r = evaluate_fewshot(m, te, 2)
    assert all(v == v for v in r.values())
    with pytest.raises(ValueError, match="energy"):
        m.energy_trace(te)


def test_unknown_core_is_rejected(data):
    with pytest.raises(ValueError, match="unknown core"):
        EHOCentral(data[0], core="transformer")


def test_core_choice_survives_safe_deployment(tmp_path):
    from eho import Twin
    cfg = {"name": "t", "domain": {"name": "advdiff1d", "regimes": ["diffusive", "advective"],
                                      "episodes_per_regime": 6, "samples_per_episode": 6,
                                      "validation_episodes": 3, "calibration_episodes": 6},
           "model": {"d": 24, "n_slices": 4, "core": "attention"}, "colony": {"n_agents": 2},
           "training": {"epochs": 2, "device": "cpu"}}
    g = Twin.from_config(cfg).train(verbose=False)
    assert all(isinstance(a.core, AttentionCore) for a in g.agents)
    ds = g.domain_variant(0).generate(1, 6, "mixed", seed=5)
    q, c = {k: v[:2] for k, v in ds.items()}, {k: v[2:5] for k, v in ds.items()}
    before = g.predict(q, c)["scalars"]
    g.save(tmp_path / "m", mode="deployment")
    g2 = Twin.load(tmp_path / "m")
    assert all(isinstance(a.core, AttentionCore) for a in g2.agents)
    assert torch.allclose(before, g2.predict(q, c)["scalars"], atol=1e-5)


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_operators_learn_and_finetune(data, name):
    dom, tr, te = data
    torch.manual_seed(0)
    m = create_operator(name, dom, example=tr)
    out = m(te)
    assert out["fields"].shape == te["fields"].shape and out["scalars"].shape == te["scalars"].shape
    log = fit_operator(m, tr, epochs=6)
    assert log["loss"][-1] < log["loss"][0]
    before = [p.detach().clone() for p in m.parameters()]
    r = finetune_fewshot(None, m, te, 2, steps=3, lr=1e-3, mode="everything")
    assert r["scalars_MAE"] == r["scalars_MAE"] and n_parameters(m) > 0
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))     # fine-tuning uses a copy


def test_fno_needs_regular_grid_and_deeponet_fixed_sensors(data):
    blood = create_domain("blood")
    with pytest.raises(ValueError, match="mesh"):
        create_operator("fno", blood)
    ds = blood.generate(2, 4, "healthy", 0)
    for n in ("deeponet", "transolver", "mlp_per_point"):
        assert create_operator(n, blood, example=ds)(ds)["fields"].shape == ds["fields"].shape
    dom, tr, _ = data
    m = create_operator("deeponet", dom, example=tr)
    with pytest.raises(ValueError, match="sensors"):
        m({k: (v[:, ::2] if v.dim() == 3 else v) for k, v in tr.items()})
    with pytest.raises(ValueError, match="example"):
        create_operator("deeponet", dom)


def test_fno_is_translation_equivariant(data):
    """A Fourier layer commutes with translations of the periodic mesh."""
    from eho.operators import _FourierLayer
    torch.manual_seed(0)
    c, v = _FourierLayer(8, 6), torch.randn(2, 8, 32)
    assert torch.allclose(c(torch.roll(v, 5, -1)), torch.roll(c(v), 5, -1), atol=1e-5)


def _write(dir_, dom, s, models):
    json.dump({"domain": dom, "seed": s, "models": models}, open(dir_ / f"baselines_{dom}_s{s}.json", "w"))


def test_statistics_tables_and_non_inferiority(tmp_path, capsys):
    est = _module("analysis/stats.py", "t_statistic")
    row = lambda e: {**{f"k={k}": {"scalars_MAE": e, "fields_L2rel": e} for k in (0, 2, 5)},
                      "adaptation": "memory", "parameters": 10, "training_seconds": 1.0}
    for s in range(6):
        _write(tmp_path, "burgers1d", s, {"eho": row(0.20 + 0.001 * s), "transolver": row(0.30 + 0.001 * s),
                                            "deeponet": row(0.10 + 0.002 * s), "fno": {"not_applicable": "x"}})
    est.DIR = str(tmp_path)
    est.baselines()
    out = capsys.readouterr().out
    assert "vs Transolver" in out and "NON-INFERIOR" in out.split("vs Transolver")[1].splitlines()[0]
    assert "not shown" in out.split("vs DeepONet")[1].splitlines()[0]
    assert "not applicable" in out
    assert "not evaluable" in est.phrase_ni({0: 1.0, 1: 1.0}, {0: 1.0, 1: 1.1})
    # a stopping run with other strategies no longer aborts the summary
    json.dump({"domain": "x", "seed": 0, "strategies": {"other": [{}]}},
              open(tmp_path / "budget_x_s0_other_exhaust2.json", "w"))
    est.exhaustion()


def test_grid_covers_baselines():
    grid = _module("experiments/grid.py", "grid_t")
    script, template, with_rate, _, _ = grid.EXPERIMENTS["baselines"]
    assert (ROOT / "experiments" / script).exists() and with_rate
    assert template.format(d="blood", t="cos", s=3) == "baselines_bloodcos_s3.json"
