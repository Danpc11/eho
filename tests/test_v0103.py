"""Tests for v0.10.3: Bayesian memory of scalars and fields on top of any base predictor."""
import importlib.util
import pathlib

import pytest
import torch

from eho.domains import create_domain, concat
from eho.domains.base import subset
from eho.central import EHOCentral
from eho.operators import create_operator, fit_operator, OPERATORS
from eho.train_central import fit_central
from eho.bayes_memory import (BayesianFieldMemory, fit_bayes_field_memory, predict_bayes_fields,
                               base_features_tokens)

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def data():
    dom = create_domain("burgers1d")
    tr = concat(dom.generate(8, 6, "viscous", 0), dom.generate(8, 6, "low_viscosity", 1))
    return dom, tr, dom.generate(1, 10, "intermediate", 2)


@pytest.fixture(scope="module")
def fno(data):
    dom, tr, _ = data
    torch.manual_seed(0)
    m = create_operator("fno", dom, example=tr)
    fit_operator(m, tr, epochs=4)
    return m, fit_bayes_field_memory([m], tr, r=3, steps=40)


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_operators_expose_features(data, name):
    dom, tr, _ = data
    rep = create_operator(name, dom, example=tr).representations(tr)
    assert rep["pooled"].shape[0] == tr["points"].shape[0] and rep["pooled"].dim() == 2
    assert rep["tokens"].shape[:2] == tr["points"].shape[:2]


def test_central_exposes_tokens(data):
    dom, tr, _ = data
    rep = EHOCentral(dom, d=24, n_slices=4).representations(tr)
    assert rep["tokens"].shape == (*tr["points"].shape[:2], 24)


def test_no_context_recovers_base_and_predictor_is_untouched(data, fno):
    _, _, ep = data
    m, mb = fno
    before = [p.detach().clone() for p in m.parameters()]
    r = predict_bayes_fields(mb, [m], ep)
    o = m(ep)
    assert torch.allclose(r["scalars"], o["scalars"], atol=1e-6) and torch.allclose(r["fields"], o["fields"], atol=1e-6)
    assert torch.equal(r["Sigma"], torch.eye(mb.r))
    predict_bayes_fields(mb, [m], subset(ep, torch.arange(5, 10)), subset(ep, torch.arange(5)))
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))


def test_field_measurements_never_increase_uncertainty(data, fno):
    """Σ with fields ⪯ Σ with scalars only ⪯ Σ with fewer measurements ⪯ I (Loewner order)."""
    _, _, ep = data
    m, mb = fno
    q = subset(ep, torch.arange(6, 10))
    S = lambda k, fields: predict_bayes_fields(mb, [m], q, subset(ep, torch.arange(k)), use_fields=fields)["Sigma"]
    smaller = lambda A, B: torch.linalg.eigvalsh(B - A).min() > -1e-5
    assert smaller(S(1, False), torch.eye(mb.r)) and smaller(S(3, False), S(1, False))
    assert smaller(S(3, True), S(3, False)) and smaller(S(5, True), S(3, True))
    assert 0 < float(mb.temp.detach()) <= 1


def test_posterior_with_fields_matches_closed_form():
    torch.manual_seed(0)
    mb = BayesianFieldMemory(5, 2, 7, 1, r=3).double()
    Jc, ec = torch.randn(2, 2, 3).double(), torch.randn(2, 2).double()
    Jf, ef = torch.randn(2, 9, 1, 3).double(), torch.randn(2, 9, 1).double()
    m, S = mb.posterior_fields(Jc, ec, Jf, ef)
    # the same posterior stacking all observations as a Bayesian linear regression
    H = torch.cat([Jc.reshape(-1, 3), Jf.reshape(-1, 3)])
    w = torch.cat([(1 / mb.R).repeat(2), (mb.temp / mb.Rf).repeat(18)]).double()
    y = torch.cat([ec.reshape(-1), ef.reshape(-1)])
    S2 = torch.linalg.inv(torch.eye(3).double() + H.T @ (w[:, None] * H))
    assert torch.allclose(S, S2, atol=1e-10) and torch.allclose(m, S2 @ H.T @ (w * y), atol=1e-10)


def test_works_on_eho_and_on_point_cloud_domain():
    dom = create_domain("blood")
    tr = concat(dom.generate(6, 6, "healthy", 0), dom.generate(6, 6, "t2d", 1))
    torch.manual_seed(0)
    m = EHOCentral(dom, d=24, n_slices=4, core="none", d_val=int(dom.memory_values(tr).shape[-1]))
    fit_central(m, tr, tr, epochs=2)
    mb = fit_bayes_field_memory([m.eval()], tr, r=3, steps=20)
    ep = dom.generate(1, 8, "prediabetes", 3)
    r = predict_bayes_fields(mb, [m], subset(ep, torch.arange(3, 8)), subset(ep, torch.arange(3)))
    assert r["fields"].shape == ep["fields"][3:].shape and torch.isfinite(r["fields"]).all()
    assert (r["std"] > 0).all()
    mu, f, muf, tok = base_features_tokens([m, m], ep)                     # several members: concatenated features
    assert f.shape[1] == 48 and tok.shape[-1] == 48


def test_grid_covers_system_experiment():
    spec = importlib.util.spec_from_file_location("grid_t3", ROOT / "experiments/grid.py")
    grid = importlib.util.module_from_spec(spec); spec.loader.exec_module(grid)
    script, template, with_rate, _, _ = grid.EXPERIMENTS["system"]
    assert (ROOT / "experiments" / script).exists()
    assert template.format(d="blood", t="cos", s=1) == "system_bloodcos_s1.json"
