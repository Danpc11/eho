"""Pruebas de la v0.10.4: memoria bayesiana de campos integrada en Gemelo, con certificado y centinela."""
import copy

import pytest
import torch

CFG = {"nombre": "t", "dominio": {"nombre": "edp1d", "regimenes": ["difusivo", "advectivo"], "episodios_por_regimen": 10,
                                  "muestras_por_episodio": 8, "episodios_validacion": 20, "episodios_calibracion": 120},
       "modelo": {"d": 24, "n_slices": 4}, "colmena": {"n_agentes": 2, "riesgo": 0.2},
       "entrenamiento": {"epocas": 3, "dispositivo": "cpu"}}


@pytest.fixture(scope="module")
def gemelo():
    from eho import Gemelo
    g = Gemelo.desde_config(CFG).entrenar(verbose=False)
    g.ajustar_memoria_bayesiana(r=3, pasos=60)
    return g


def _paciente(g, n=8, regimen="mixto", seed=5):
    ep = g.dominio_variante(0).generate(1, n, regimen, seed=seed)
    return {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}


def test_field_memory_is_default_and_predicts_fields(gemelo):
    from eho.memoria_bayes import MemoriaBayesianaCampos
    assert isinstance(gemelo.mem_bayes, MemoriaBayesianaCampos)
    q, c = _paciente(gemelo)
    r0 = gemelo.predecir_bayes(q)
    assert torch.allclose(r0["campos"], r0["base_campos"]) and torch.allclose(r0["escalares"], r0["base"])
    r = gemelo.predecir_bayes(q, c)
    assert r["campos"].shape == q["fields"].shape and (r["desviacion_campos"] > 0).all()
    # medir también los campos nunca aumenta la incertidumbre (orden de Loewner)
    S_esc = gemelo.predecir_bayes(q, c, usar_campos=False)["Sigma"]
    assert torch.linalg.eigvalsh(S_esc - r["Sigma"]).min() > -1e-5
    assert not r["aceptado"].any() and r["certificado"] is False          # sin calibrar: no cubre nada


def test_scalar_memory_still_available():
    from eho import Gemelo
    from eho.memoria_bayes import MemoriaBayesianaCampos
    g = Gemelo.desde_config({**CFG, "colmena": {"n_agentes": 1}}).entrenar(verbose=False)
    mb = g.ajustar_memoria_bayesiana(r=2, pasos=10, campos=False)
    assert not isinstance(mb, MemoriaBayesianaCampos)
    q, c = _paciente(g)
    assert "campos" not in g.predecir_bayes(q, c)


def test_certificate_is_per_protocol_and_bound_to_memory(gemelo):
    g = copy.deepcopy(gemelo)
    info = g.calibrar_bayes(protocolos=[1, 2])
    assert set(info) == {1, 2} and all(i["n_calibracion"] > 0 for i in info.values())
    q, c = _paciente(g)
    r = g.predecir_bayes(q, c)
    cert = g.cert_bayes[2]
    assert r["k_contexto_usado"] == 2 and cert.delta == pytest.approx(g.cfg.colmena.delta / 2)   # δ por protocolo
    assert torch.equal(r["aceptado"], cert.apoyo(r["desviacion"]) >= cert.umbral) or not cert.info["certificado"]
    # k = 3 no tiene certificado: no acepta nada
    q3, c3 = {k: v[3:] for k, v in q.items()}, {k: torch.cat([c[k], q[k][:1]]) for k in q}
    assert not g.predecir_bayes(q3, c3)["aceptado"].any()
    # si la memoria cambia, el certificado deja de valer
    with torch.no_grad():
        g.mem_bayes.log_sigma.add_(0.01)
    assert not g.predecir_bayes(q, c)["aceptado"].any()


def test_certificate_refuses_when_failures_are_frequent(gemelo):
    g = copy.deepcopy(gemelo)
    g.cfg.colmena.tolerancia = 1e-4                                       # casi todo falla
    info = g.calibrar_bayes()
    assert not info[2]["certificado"]
    q, c = _paciente(g)
    assert not g.predecir_bayes(q, c)["aceptado"].any()


def test_certificate_requires_disjoint_reference_and_calibration(gemelo):
    g = copy.deepcopy(gemelo)
    cal = g.datos_calibracion()
    with pytest.raises(Exception):
        g.calibrar_bayes(calib=cal, referencia=cal)


def test_sentinel_controls_false_alarms_and_sees_hidden_change(gemelo):
    g = copy.deepcopy(gemelo)
    g.calibrar_centinela_bayes(alpha=0.1)
    conocidos = g.dominio_variante(0).generate(40, 8, "difusivo", seed=321)
    v = g.vigilar_bayes(conocidos)
    falsas = sum(e == "fuera_de_dominio" for e in v["estados"]) / len(v["estados"])
    assert falsas <= 0.25                                                 # α = 0.1, con holgura de muestreo
    cambiados = copy.deepcopy(conocidos)
    cambiados["scalars"] = cambiados["scalars"] * 3.0 + 1.0               # mismas entradas, otra respuesta
    assert all(e == "fuera_de_dominio" for e in g.vigilar_bayes(cambiados)["estados"])
    with torch.no_grad():
        g.mem_bayes.log_sigma.add_(0.01)
    with pytest.raises(RuntimeError):
        g.vigilar_bayes(conocidos)


def test_certificate_and_sentinel_survive_save_and_load(gemelo, tmp_path):
    from eho import Gemelo
    g = copy.deepcopy(gemelo)
    g.calibrar_bayes(senal="bayes+ensamble")
    g.calibrar_centinela_bayes(alpha=0.1)
    q, c = _paciente(g)
    r = g.predecir_bayes(q, c)
    ds = g.dominio_variante(0).generate(6, 8, "mixto", seed=9)
    p = g.vigilar_bayes(ds)["p_valor"]
    for modo, pk in (("despliegue", False), ("reanudar", True)):
        g.guardar(tmp_path / f"{modo}.eho", modo=modo)
        h = Gemelo.cargar(tmp_path / f"{modo}.eho", permitir_pickle=pk)
        r2 = h.predecir_bayes(q, c)
        assert torch.allclose(r["campos"], r2["campos"], atol=1e-6) and torch.equal(r["aceptado"], r2["aceptado"])
        assert h.cert_bayes[2].senal == "bayes+ensamble"
        assert torch.allclose(p, h.vigilar_bayes(ds)["p_valor"], equal_nan=True)


# ------------------------------------------------------------------ regla compuesta (centinela + certificado)
def test_context_surprise_is_order_invariant_and_needs_context(gemelo):
    from eho.sistema_bayes import rasgos, sorpresa_contexto
    ep = gemelo.dominio_variante(0).generate(1, 5, "mixto", seed=11)
    R = rasgos(gemelo.mem_bayes, gemelo.agentes, ep)
    a = sorpresa_contexto(gemelo.mem_bayes, R, ep["scalars"], torch.arange(4), ep["fields"])
    b = sorpresa_contexto(gemelo.mem_bayes, R, ep["scalars"], torch.tensor([3, 1, 0, 2]), ep["fields"])
    assert a == pytest.approx(b, rel=1e-5) and a > 0
    assert sorpresa_contexto(gemelo.mem_bayes, R, ep["scalars"], torch.arange(0)) != sorpresa_contexto(
        gemelo.mem_bayes, R, ep["scalars"], torch.arange(0))                        # NaN


def test_composite_rule_rejects_alarmed_patients_and_survives_save(gemelo, tmp_path):
    from eho import Gemelo
    g = copy.deepcopy(gemelo)
    g.calibrar_bayes(protocolos=[0, 2], compuesto=True, alpha_centinela=0.1)
    assert g.cert_bayes[0].centinela is None and g.cert_bayes[2].centinela is not None
    q, c = _paciente(g)
    r = g.predecir_bayes(q, c)
    assert r["compuesto"] and 0 < r["p_centinela_contexto"] <= 1
    malo = {k: v.clone() for k, v in c.items()}
    malo["scalars"][0] = malo["scalars"][0] * 4.0 + 2.0                     # el contexto se contradice a sí mismo
    rm = g.predecir_bayes(q, malo)
    assert rm["p_centinela_contexto"] <= 0.1 and not rm["aceptado"].any()
    for modo, pk in (("despliegue", False), ("reanudar", True)):
        g.guardar(tmp_path / f"c_{modo}.eho", modo=modo)
        h = Gemelo.cargar(tmp_path / f"c_{modo}.eho", permitir_pickle=pk)
        r2 = h.predecir_bayes(q, c)
        assert r2["compuesto"] and r2["p_centinela_contexto"] == pytest.approx(r["p_centinela_contexto"])
        assert torch.equal(r["aceptado"], r2["aceptado"])


def test_composite_calibration_sets_must_be_disjoint(gemelo):
    g = copy.deepcopy(gemelo)
    cal = g.datos_calibracion()
    with pytest.raises(Exception):
        g.calibrar_bayes(compuesto=True, calib=cal, calib_centinela=cal)


def test_context_signal_inflates_uncertainty_and_is_certified(gemelo):
    from eho.sistema_bayes import inflar_por_contexto
    d = torch.tensor([[1.0, 2.0]])
    assert torch.equal(inflar_por_contexto(d, 0.3), d) and torch.equal(inflar_por_contexto(d, float("nan")), d)
    assert torch.allclose(inflar_por_contexto(d, 4.0), 2 * d)
    g = copy.deepcopy(gemelo)
    q, c = _paciente(g)
    base = g.predecir_bayes(q, c)["desviacion"]
    g.calibrar_bayes(protocolos=[2], senal="bayes+contexto", compuesto=True)
    r = g.predecir_bayes(q, c)
    assert (r["desviacion"] >= base - 1e-6).all() and r["sorpresa_contexto"] > 0
    assert torch.allclose(r["desviacion"], inflar_por_contexto(base, r["sorpresa_contexto"]))


# ------------------------------------------------------------------ predictor base configurable
@pytest.mark.parametrize("predictor", ["fno", "deeponet"])
def test_operator_predictor_full_system_and_safe_save(predictor, tmp_path):
    from eho import Gemelo
    from eho.operadores import Operador
    cfg = {**CFG, "dominio": {**CFG["dominio"], "nombre": "burgers1d", "regimenes": ["viscoso", "poco_viscoso"],
                              "episodios_validacion": 20},
           "modelo": {"predictor": predictor}, "colmena": {"n_agentes": 2, "riesgo": 0.2}}
    g = Gemelo.desde_config(cfg).entrenar(verbose=False)
    assert all(isinstance(a, Operador) for a in g.agentes) and g.valor is None
    g.ajustar_memoria_bayesiana(r=3, pasos=30)
    g.calibrar_bayes(protocolos=[2], senal="bayes+contexto", compuesto=True)
    g.calibrar_centinela_bayes(alpha=0.1)
    ep = g.dominio_variante(0).generate(1, 8, "intermedio", seed=5)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    r = g.predecir_bayes(q, c)
    assert r["campos"].shape == q["fields"].shape and r["compuesto"]
    with pytest.raises(RuntimeError, match="EHO"):
        g.proponer(ep)
    with pytest.raises(RuntimeError, match="predictor base"):
        g.incorporar(ep)
    g.guardar(tmp_path / "m.eho", modo="despliegue")                     # formato seguro, sin pickle
    h = Gemelo.cargar(tmp_path / "m.eho")
    r2 = h.predecir_bayes(q, c)
    assert torch.allclose(r["escalares"], r2["escalares"], atol=1e-5) and torch.equal(r["aceptado"], r2["aceptado"])
    assert h.cfg.modelo.predictor == predictor
