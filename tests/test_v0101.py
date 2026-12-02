"""Pruebas de la v0.10.1: defectos encontrados en la auditoría del 2 de diciembre de 2026."""
import copy
import importlib.util
import os
import pathlib

import pytest
import torch

CFG = {"nombre": "t", "dominio": {"nombre": "edp1d", "regimenes": ["difusivo", "advectivo"], "episodios_por_regimen": 10,
                                  "muestras_por_episodio": 8, "episodios_validacion": 4, "episodios_calibracion": 40},
       "modelo": {"d": 24, "n_slices": 4}, "colmena": {"n_agentes": 2},
       "entrenamiento": {"epocas": 3, "dispositivo": "cpu"},
       "activo": {"presupuesto": 4, "epocas_ajuste": 1, "repeticion": 4, "ganancia": "medida", "presupuesto_total": None}}


@pytest.fixture(scope="module")
def gemelo():
    from eho import Gemelo
    g = Gemelo.desde_config(CFG).entrenar(verbose=False)
    g.ajustar_memoria_bayesiana(r=3, pasos=40)
    return g


def test_measured_gain_reference_is_random_and_sees_current_round(gemelo, monkeypatch):
    g = copy.deepcopy(gemelo)
    cand = g.dominio_variante(0).generate(8, 8, "mixto", seed=3)
    vistos = []
    real = type(g)._riesgo_referencia

    def espia(self, escala):
        vistos.append(sum(d["episode"].unique().numel() for d in getattr(self, "_referencia", [])))
        return real(self, escala)
    monkeypatch.setattr(type(g), "_riesgo_referencia", espia)
    g.incorporar(cand)
    assert vistos == [2, 2]                    # "antes" y "después" se miden con los 2 apartados de ESTA ronda
    apartados = set(g._referencia[0]["episode"].unique().tolist())
    g2 = copy.deepcopy(gemelo); g2.incorporar(cand)
    assert apartados == set(g2._referencia[0]["episode"].unique().tolist())      # reproducible
    # no son siempre "los dos de identificador más alto": en tres rondas seguidas cambia la posición
    posiciones = set()
    for r in range(3):
        lote = g2.dominio_variante(0).generate(8, 8, "mixto", seed=40 + r)
        g2.incorporar(lote)
        orig = lote["episode"].unique().tolist()
        ref = g2._referencia[-1]
        mask = torch.stack([(lote["points"] == ref["points"][i]).flatten(1).all(1) for i in range(ref["points"].shape[0])]).any(0)
        posiciones |= set(lote["episode"][mask].unique().tolist())
    assert posiciones - {6, 7}


def test_predecir_bayes_validates_context_like_predecir(gemelo):
    d0 = gemelo.dominio_variante(0)
    a, b = d0.generate(1, 8, "mixto", seed=5), d0.generate(1, 8, "mixto", seed=6)
    b["episode"] = b["episode"] + 9
    with pytest.raises(ValueError):
        gemelo.predecir_bayes({k: v[2:] for k, v in a.items()}, {k: v[:2] for k, v in b.items()})
    with pytest.raises(ValueError):
        gemelo.predecir_bayes({k: v[:4] for k, v in a.items()}, {k: v[:2] for k, v in a.items()})
    gemelo.predecir_bayes({k: v[2:] for k, v in a.items()}, {k: v[:2] for k, v in a.items()})


def test_bayesian_memory_survives_save_and_load(gemelo, tmp_path):
    from eho import Gemelo
    ep = gemelo.dominio_variante(0).generate(1, 8, "mixto", seed=5)
    q, c = {k: v[2:] for k, v in ep.items()}, {k: v[:2] for k, v in ep.items()}
    r = gemelo.predecir_bayes(q, c)
    for modo, pickle in (("despliegue", False), ("reanudar", True)):
        gemelo.guardar(tmp_path / f"{modo}.eho", modo=modo)
        h = Gemelo.cargar(tmp_path / f"{modo}.eho", permitir_pickle=pickle)
        r2 = h.predecir_bayes(q, c)
        assert torch.allclose(r["escalares"], r2["escalares"], atol=1e-6) and torch.allclose(r["desviacion"], r2["desviacion"], atol=1e-6)


def test_provenance_and_definitive_runs(monkeypatch, tmp_path):
    from eho.procedencia import procedencia, directorio_resultados
    from eho.preregistro import cargar
    p = procedencia()
    assert {"version", "commit", "preregistro", "torch", "python", "fecha_utc"} <= set(p) and len(p["preregistro"]["huella"]) == 64
    monkeypatch.setenv("EHO_RESULTADOS", str(tmp_path / "campana"))
    assert directorio_resultados() == str(tmp_path / "campana") and (tmp_path / "campana").is_dir()
    if not cargar()["confirmado"]:
        monkeypatch.setenv("EHO_DEFINITIVO", "1")
        with pytest.raises(RuntimeError):
            procedencia()                                  # sin prerregistro confirmado no hay corrida definitiva


def test_grid_covers_experiments_and_writes_per_campaign():
    spec = importlib.util.spec_from_file_location("rejilla", "experiments/rejilla.py")
    rej = importlib.util.module_from_spec(spec); spec.loader.exec_module(rej)
    assert {"novedad", "pocos_ejemplos", "presupuesto", "parada", "abstencion", "memoria_bayes"} <= set(rej.EXPERIMENTOS)
    for script, plantilla, *_ in rej.EXPERIMENTOS.values():
        fuente = pathlib.Path("experiments", script).read_text()
        assert "directorio_resultados()" in fuente and 'f"results/' not in fuente and 'procedencia()' in fuente


def test_results_history_is_complete():
    txt = pathlib.Path("RESULTADOS.md").read_text()
    for v in ("v0.1 ", "v0.4", "v0.7", "v0.9.1", "v0.9.4", "v0.9.5", "v0.9.6", "v0.9.7", "v0.10"):
        assert f"# Resultados {v}" in txt, v               # se había truncado entre v0.9.5 y v0.10.0
