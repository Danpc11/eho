"""Línea de comandos de punta a punta (v0.10.4): entrenar, memoria, predecir --bayes, vigilar, errores."""
import json

import pytest
import torch
import yaml

from eho.__main__ import main
from eho.dominios import crear_dominio


def test_cli_full_cycle(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("EHO_DEVICE", "cpu")
    main(["config-ejemplo", "edp1d", "-o", str(tmp_path / "c.yaml")])
    cfg = yaml.safe_load((tmp_path / "c.yaml").read_text())
    cfg["dominio"].update(episodios_por_regimen=10, episodios_calibracion=60)
    cfg["colmena"]["n_agentes"] = 2
    cfg["entrenamiento"]["epocas"] = 2
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    d = crear_dominio("edp1d")
    ep = d.generate(1, 8, "difusivo", seed=99)
    torch.save({k: v[2:] for k, v in ep.items()}, tmp_path / "q.pt")
    torch.save({k: v[:2] for k, v in ep.items()}, tmp_path / "ctx.pt")
    torch.save(d.generate(12, 8, "difusivo", seed=8), tmp_path / "pac.pt")
    m, mb = str(tmp_path / "m.eho"), str(tmp_path / "mb.eho")
    main(["entrenar", str(tmp_path / "c.yaml"), "-o", m])
    with pytest.raises(SystemExit, match="permitir-pickle"):           # mensaje claro, no un traceback
        main(["info", m])
    main(["memoria", m, "--permitir-pickle", "--pasos", "20", "-o", mb, "--despliegue"])
    capsys.readouterr()
    main(["predecir", mb, str(tmp_path / "q.pt"), "--contexto", str(tmp_path / "ctx.pt"), "--bayes"])
    r = json.loads(capsys.readouterr().out)
    assert r["muestras"] == 6 and r["regla_compuesta"] and 0 < r["p_centinela_contexto"] <= 1
    main(["vigilar", mb, str(tmp_path / "pac.pt")])
    v = json.loads(capsys.readouterr().out)
    assert len(v["pacientes"]) == 12 and {p["estado"] for p in v["pacientes"]} <= {
        "compatible", "fuera_de_dominio", "evidencia_insuficiente"}
    main(["info", mb])
    assert json.loads(capsys.readouterr().out)["memoria_bayesiana"]["centinela"]
