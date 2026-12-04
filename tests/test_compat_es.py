"""v0.11.0: the Spanish names of earlier versions keep working (modules, classes, methods, keyword
arguments, result keys, configuration keys and values, CLI commands and environment variables)."""
import os

import pytest
import torch

CFG_ES = {"nombre": "t", "dominio": {"nombre": "edp1d", "regimenes": ["difusivo"], "episodios_por_regimen": 8,
                                     "muestras_por_episodio": 4, "episodios_validacion": 4, "episodios_calibracion": 30},
          "modelo": {"d": 24, "n_slices": 4, "memoria": "completa", "novedad": "coseno"},
          "colmena": {"n_agentes": 2, "calibracion": "ltt", "riesgo": 0.3, "delta": 0.2},
          "entrenamiento": {"epocas": 2, "dispositivo": "cpu"}}


@pytest.fixture(scope="module")
def gemelo():
    from eho.gemelo import Gemelo                                  # old module and class name
    g = Gemelo.desde_config(CFG_ES).entrenar(verbose=False)
    g.ajustar_memoria_bayesiana(pasos=50)
    g.calibrar_bayes(senal="bayes+contexto", compuesto=True)       # old keyword names and values
    g.calibrar_centinela_bayes()
    return g


def test_old_config_keys_and_values_are_translated():
    from eho import Config
    c = Config.desde_dict(CFG_ES)
    assert c.domain.name == "advdiff1d" and c.domain.regimes == ["diffusive"]
    assert c.colony.n_agents == 2 and c.colmena.n_agentes == 2 and c.model.memory == "full"
    assert c.model.novelty == "cosine" and c.a_dict()["colony"]["calibration"] == "ltt"


def test_old_modules_classes_and_domain_names():
    from eho import Gemelo, Twin
    from eho.dominios import crear_dominio, Sangre
    from eho.sistema_bayes import CertificadoBayes, BayesCertificate
    assert Gemelo is Twin and CertificadoBayes is BayesCertificate and Sangre.__name__ == "Blood"
    d = crear_dominio("edp1d")
    assert d.name == "advdiff1d"
    a, b = d.generate(2, 3, "difusivo", seed=1), d.generate(2, 3, "diffusive", seed=1)
    assert torch.equal(a["scalars"], b["scalars"])                 # old regime name, same data


def test_old_methods_attributes_and_result_keys(gemelo):
    ep = gemelo.dominio_variante(0).generate(1, 6, "difusivo", seed=31)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    r = gemelo.predecir_bayes(q, c)
    assert torch.equal(r["escalares"], r["scalars"]) and torch.equal(r["desviacion"], r["std"])
    assert "aceptado" in r and r.get("p_centinela_contexto") == r["p_context_sentinel"]
    assert gemelo.agentes is gemelo.agents and gemelo.cfg.colmena is gemelo.cfg.colony
    assert gemelo.cert_bayes[2].senal == "bayes+context"
    est = gemelo.vigilar_bayes(ep)["estados"]
    assert set(est) <= {"compatible", "out_of_distribution", "insufficient_evidence"}


def test_safe_save_roundtrip_with_old_names(gemelo, tmp_path):
    from eho.gemelo import Gemelo
    gemelo.guardar(tmp_path / "m.eho", modo="despliegue")
    assert torch.load(tmp_path / "m.eho", weights_only=True)["format"] == "eho-safe-1"
    h = Gemelo.cargar(tmp_path / "m.eho")
    ep = h.dominio_variante(0).generate(1, 6, "difusivo", seed=32)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    assert torch.allclose(h.predecir_bayes(q, c)["escalares"], gemelo.predecir_bayes(q, c)["escalares"], atol=1e-6)


def test_old_spanish_safe_file_is_recognized():
    from eho._compat import is_safe_format, translate
    assert is_safe_format({"formato": "eho-seguro-1"}) and is_safe_format({"format": "eho-safe-1"})
    s = translate({"agentes": [{"state": {"rama.0.weight": 1}}], "colmena": {"n_agentes": 2}})
    assert s == {"agents": [{"state": {"branch.0.weight": 1}}], "colony": {"n_agents": 2}}


def test_old_cli_words_and_environment(monkeypatch):
    from eho._compat import translate_argv, copy_old_env
    assert translate_argv(["entrenar", "c.yaml", "--salida", "m.eho", "--permitir-pickle", "--epocas=3"]) == \
        ["train", "c.yaml", "--output", "m.eho", "--allow-pickle", "--epochs=3"]
    monkeypatch.setenv("EHO_HILOS", "3")
    monkeypatch.delenv("EHO_THREADS", raising=False)
    copy_old_env()
    assert os.environ["EHO_THREADS"] == "3"


def test_certificates_fingerprinted_by_v0104_are_rebound_only_if_intact(gemelo):
    """Up to v0.10.4 the fingerprint used the Spanish protocol description; such files must still accept,
    but only if the agents and memory are exactly the calibrated ones."""
    import copy
    from eho.bayes_system import system_fingerprint, rebind_legacy_fingerprints
    g = copy.deepcopy(gemelo)
    cert, mb = g.cert_bayes[2], g.mem_bayes
    cen = cert.sentinel
    cen.fingerprint = system_fingerprint(g.agents, mb, cen.legacy_description())      # as v0.10.4 wrote it
    cert.fingerprint = system_fingerprint(g.agents, mb, cert.legacy_description())
    ep = g.dominio_variante(0).generate(1, 6, "difusivo", seed=33)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    assert not g.predict_bayes(q, c)["accepted"].any()                              # not bound yet
    assert rebind_legacy_fingerprints(g.agents, mb, [cert]) == 2
    assert torch.equal(g.predict_bayes(q, c)["accepted"], gemelo.predict_bayes(q, c)["accepted"])
    bad = copy.deepcopy(gemelo)                                                      # tampered agents: stays invalid
    bad.cert_bayes[2].fingerprint = system_fingerprint(bad.agents, bad.mem_bayes, bad.cert_bayes[2].legacy_description())
    with torch.no_grad():
        next(bad.agents[0].parameters()).add_(1e-3)
    assert rebind_legacy_fingerprints(bad.agents, bad.mem_bayes, [bad.cert_bayes[2]]) == 0
