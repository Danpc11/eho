"""Pruebas de la v0.10.2: líneas base de operador, ablación del núcleo y estadística de no inferioridad."""
import importlib.util
import json
import pathlib

import pytest
import torch

from eho.dominios import crear_dominio, concat
from eho.central import EHOCentral
from eho.hopfield import AttentionCore, IdentityCore, EnergyHopfieldCore
from eho.operadores import OPERADORES, crear_operador, fit_operador, n_parametros
from eho.train_central import fit_central, evaluate_fewshot
from eho.baselines import finetune_fewshot

RAIZ = pathlib.Path(__file__).resolve().parent.parent


def _modulo(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def datos():
    dom = crear_dominio("burgers1d")
    tr = concat(dom.generate(6, 6, "viscoso", 0), dom.generate(6, 6, "poco_viscoso", 1))
    return dom, tr, dom.generate(4, 6, "intermedio", 2)


def test_cores_share_interface():
    z = torch.randn(3, 5, 24)
    for core in (AttentionCore(24, steps=2), AttentionCore(24, steps=3, compartido=True), IdentityCore(24),
                 EnergyHopfieldCore(24, d_head=8, n_patterns=8, steps=2).eval()):
        out, E = core(z, return_energy=True)
        assert out.shape == z.shape and core(z).shape == z.shape
        assert core.norm(out).shape == z.shape
        assert (E is None) != isinstance(core, EnergyHopfieldCore)
    assert len(AttentionCore(24, steps=3, compartido=True).att) == 1
    assert torch.equal(IdentityCore(24)(z), z)


@pytest.mark.parametrize("core", ["atencion", "atencion_compartida", "ninguno"])
def test_central_trains_and_reads_context_with_any_core(datos, core):
    dom, tr, te = datos
    torch.manual_seed(0)
    m = EHOCentral(dom, d=24, n_slices=4, core=core, d_val=int(dom.memory_values(tr).shape[-1]))
    log = fit_central(m, tr, te, epochs=2)
    assert all(torch.isfinite(torch.tensor(log["perdida"])))
    r = evaluate_fewshot(m, te, 2)
    assert all(v == v for v in r.values())
    with pytest.raises(ValueError, match="energía"):
        m.energy_trace(te)


def test_unknown_core_is_rejected(datos):
    with pytest.raises(ValueError, match="core desconocido"):
        EHOCentral(datos[0], core="transformer")


def test_core_choice_survives_safe_deployment(tmp_path):
    from eho import Gemelo
    cfg = {"nombre": "t", "dominio": {"nombre": "edp1d", "regimenes": ["difusivo", "advectivo"],
                                      "episodios_por_regimen": 6, "muestras_por_episodio": 6,
                                      "episodios_validacion": 3, "episodios_calibracion": 6},
           "modelo": {"d": 24, "n_slices": 4, "nucleo": "atencion"}, "colmena": {"n_agentes": 2},
           "entrenamiento": {"epocas": 2, "dispositivo": "cpu"}}
    g = Gemelo.desde_config(cfg).entrenar(verbose=False)
    assert all(isinstance(a.core, AttentionCore) for a in g.agentes)
    ds = g.dominio_variante(0).generate(1, 6, "mixto", seed=5)
    q, c = {k: v[:2] for k, v in ds.items()}, {k: v[2:5] for k, v in ds.items()}
    antes = g.predecir(q, c)["escalares"]
    g.guardar(tmp_path / "m", modo="despliegue")
    g2 = Gemelo.cargar(tmp_path / "m")
    assert all(isinstance(a.core, AttentionCore) for a in g2.agentes)
    assert torch.allclose(antes, g2.predecir(q, c)["escalares"], atol=1e-5)


@pytest.mark.parametrize("nombre", sorted(OPERADORES))
def test_operators_learn_and_finetune(datos, nombre):
    dom, tr, te = datos
    torch.manual_seed(0)
    m = crear_operador(nombre, dom, ejemplo=tr)
    out = m(te)
    assert out["fields"].shape == te["fields"].shape and out["scalars"].shape == te["scalars"].shape
    log = fit_operador(m, tr, epochs=6)
    assert log["perdida"][-1] < log["perdida"][0]
    antes = [p.detach().clone() for p in m.parameters()]
    r = finetune_fewshot(None, m, te, 2, steps=3, lr=1e-3, mode="todo")
    assert r["escalares_MAE"] == r["escalares_MAE"] and n_parametros(m) > 0
    assert all(torch.equal(a, b) for a, b in zip(antes, m.parameters()))     # el ajuste fino usa una copia


def test_fno_needs_regular_grid_and_deeponet_fixed_sensors(datos):
    sangre = crear_dominio("sangre")
    with pytest.raises(ValueError, match="malla"):
        crear_operador("fno", sangre)
    ds = sangre.generate(2, 4, "sano", 0)
    for n in ("deeponet", "transolver", "mlp_por_punto"):
        assert crear_operador(n, sangre, ejemplo=ds)(ds)["fields"].shape == ds["fields"].shape
    dom, tr, _ = datos
    m = crear_operador("deeponet", dom, ejemplo=tr)
    with pytest.raises(ValueError, match="sensores"):
        m({k: (v[:, ::2] if v.dim() == 3 else v) for k, v in tr.items()})
    with pytest.raises(ValueError, match="ejemplo"):
        crear_operador("deeponet", dom)


def test_fno_is_translation_equivariant(datos):
    """Una capa de Fourier conmuta con las traslaciones de la malla periódica."""
    from eho.operadores import _CapaFourier
    torch.manual_seed(0)
    c, v = _CapaFourier(8, 6), torch.randn(2, 8, 32)
    assert torch.allclose(c(torch.roll(v, 5, -1)), torch.roll(c(v), 5, -1), atol=1e-5)


def _escribe(dir_, dom, s, modelos):
    json.dump({"dominio": dom, "semilla": s, "modelos": modelos}, open(dir_ / f"lineas_base_{dom}_s{s}.json", "w"))


def test_statistics_tables_and_non_inferiority(tmp_path, capsys):
    est = _modulo("analisis/estadistica.py", "estadistica_t")
    fila = lambda e: {**{f"k={k}": {"escalares_MAE": e, "campos_L2rel": e} for k in (0, 2, 5)},
                      "adaptacion": "memoria", "parametros": 10, "segundos_entrenamiento": 1.0}
    for s in range(6):
        _escribe(tmp_path, "burgers1d", s, {"eho": fila(0.20 + 0.001 * s), "transolver": fila(0.30 + 0.001 * s),
                                            "deeponet": fila(0.10 + 0.002 * s), "fno": {"no_aplica": "x"}})
    est.DIR = str(tmp_path)
    est.lineas_base()
    out = capsys.readouterr().out
    assert "frente a Transolver" in out and "NO INFERIOR" in out.split("frente a Transolver")[1].splitlines()[0]
    assert "no se demuestra" in out.split("frente a DeepONet")[1].splitlines()[0]
    assert "no aplica" in out
    assert "no evaluable" in est.frase_ni({0: 1.0, 1: 1.0}, {0: 1.0, 1: 1.1})
    # una corrida de parada con otras estrategias ya no aborta el resumen
    json.dump({"dominio": "x", "semilla": 0, "estrategias": {"otra": [{}]}},
              open(tmp_path / "presupuesto_x_s0_otra_agota2.json", "w"))
    est.agotamiento()


def test_grid_covers_baselines():
    rej = _modulo("experiments/rejilla.py", "rejilla_t")
    script, plantilla, con_tasa, _, _ = rej.EXPERIMENTOS["lineas_base"]
    assert (RAIZ / "experiments" / script).exists() and con_tasa
    assert plantilla.format(d="sangre", t="cos", s=3) == "lineas_base_sangrecos_s3.json"
