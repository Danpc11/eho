"""Pruebas de la v0.10.3: memoria bayesiana de escalares y campos sobre cualquier predictor base."""
import importlib.util
import pathlib

import pytest
import torch

from eho.dominios import crear_dominio, concat
from eho.dominios.base import subset
from eho.central import EHOCentral
from eho.operadores import crear_operador, fit_operador, OPERADORES
from eho.train_central import fit_central
from eho.memoria_bayes import (MemoriaBayesianaCampos, fit_memoria_bayes_campos, predecir_bayes_campos,
                               base_features_tokens)

RAIZ = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def datos():
    dom = crear_dominio("burgers1d")
    tr = concat(dom.generate(8, 6, "viscoso", 0), dom.generate(8, 6, "poco_viscoso", 1))
    return dom, tr, dom.generate(1, 10, "intermedio", 2)


@pytest.fixture(scope="module")
def fno(datos):
    dom, tr, _ = datos
    torch.manual_seed(0)
    m = crear_operador("fno", dom, ejemplo=tr)
    fit_operador(m, tr, epochs=4)
    return m, fit_memoria_bayes_campos([m], tr, r=3, steps=40)


@pytest.mark.parametrize("nombre", sorted(OPERADORES))
def test_operators_expose_features(datos, nombre):
    dom, tr, _ = datos
    rep = crear_operador(nombre, dom, ejemplo=tr).representations(tr)
    assert rep["pooled"].shape[0] == tr["points"].shape[0] and rep["pooled"].dim() == 2
    assert rep["tokens"].shape[:2] == tr["points"].shape[:2]


def test_central_exposes_tokens(datos):
    dom, tr, _ = datos
    rep = EHOCentral(dom, d=24, n_slices=4).representations(tr)
    assert rep["tokens"].shape == (*tr["points"].shape[:2], 24)


def test_no_context_recovers_base_and_predictor_is_untouched(datos, fno):
    _, _, ep = datos
    m, mb = fno
    antes = [p.detach().clone() for p in m.parameters()]
    r = predecir_bayes_campos(mb, [m], ep)
    o = m(ep)
    assert torch.allclose(r["escalares"], o["scalars"], atol=1e-6) and torch.allclose(r["campos"], o["fields"], atol=1e-6)
    assert torch.equal(r["Sigma"], torch.eye(mb.r))
    predecir_bayes_campos(mb, [m], subset(ep, torch.arange(5, 10)), subset(ep, torch.arange(5)))
    assert all(torch.equal(a, b) for a, b in zip(antes, m.parameters()))


def test_field_measurements_never_increase_uncertainty(datos, fno):
    """Σ con campos ⪯ Σ solo con escalares ⪯ Σ con menos mediciones ⪯ I (orden de Loewner)."""
    _, _, ep = datos
    m, mb = fno
    q = subset(ep, torch.arange(6, 10))
    S = lambda k, campos: predecir_bayes_campos(mb, [m], q, subset(ep, torch.arange(k)), usar_campos=campos)["Sigma"]
    menor = lambda A, B: torch.linalg.eigvalsh(B - A).min() > -1e-5
    assert menor(S(1, False), torch.eye(mb.r)) and menor(S(3, False), S(1, False))
    assert menor(S(3, True), S(3, False)) and menor(S(5, True), S(3, True))
    assert 0 < float(mb.temp.detach()) <= 1


def test_posterior_with_fields_matches_closed_form():
    torch.manual_seed(0)
    mb = MemoriaBayesianaCampos(5, 2, 7, 1, r=3).double()
    Jc, ec = torch.randn(2, 2, 3).double(), torch.randn(2, 2).double()
    Jf, ef = torch.randn(2, 9, 1, 3).double(), torch.randn(2, 9, 1).double()
    m, S = mb.posterior_campos(Jc, ec, Jf, ef)
    # la misma posterior apilando todas las observaciones como una regresión lineal bayesiana
    H = torch.cat([Jc.reshape(-1, 3), Jf.reshape(-1, 3)])
    w = torch.cat([(1 / mb.R).repeat(2), (mb.temp / mb.Rf).repeat(18)]).double()
    y = torch.cat([ec.reshape(-1), ef.reshape(-1)])
    S2 = torch.linalg.inv(torch.eye(3).double() + H.T @ (w[:, None] * H))
    assert torch.allclose(S, S2, atol=1e-10) and torch.allclose(m, S2 @ H.T @ (w * y), atol=1e-10)


def test_works_on_eho_and_on_point_cloud_domain():
    dom = crear_dominio("sangre")
    tr = concat(dom.generate(6, 6, "sano", 0), dom.generate(6, 6, "dt2", 1))
    torch.manual_seed(0)
    m = EHOCentral(dom, d=24, n_slices=4, core="ninguno", d_val=int(dom.memory_values(tr).shape[-1]))
    fit_central(m, tr, tr, epochs=2)
    mb = fit_memoria_bayes_campos([m.eval()], tr, r=3, steps=20)
    ep = dom.generate(1, 8, "prediabetes", 3)
    r = predecir_bayes_campos(mb, [m], subset(ep, torch.arange(3, 8)), subset(ep, torch.arange(3)))
    assert r["campos"].shape == ep["fields"][3:].shape and torch.isfinite(r["campos"]).all()
    assert (r["desviacion"] > 0).all()
    mu, f, muf, tok = base_features_tokens([m, m], ep)                     # varios miembros: rasgos concatenados
    assert f.shape[1] == 48 and tok.shape[-1] == 48


def test_grid_covers_system_experiment():
    spec = importlib.util.spec_from_file_location("rejilla_t3", RAIZ / "experiments/rejilla.py")
    rej = importlib.util.module_from_spec(spec); spec.loader.exec_module(rej)
    script, plantilla, con_tasa, _, _ = rej.EXPERIMENTOS["sistema"]
    assert (RAIZ / "experiments" / script).exists()
    assert plantilla.format(d="sangre", t="cos", s=1) == "sistema_sangrecos_s1.json"
