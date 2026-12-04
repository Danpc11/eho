"""End-to-end command line (v0.10.4): train, memory, predict --bayes, monitor, errors."""
import json

import pytest
import torch
import yaml

from eho.__main__ import main
from eho.domains import create_domain


def test_cli_full_cycle(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("EHO_DEVICE", "cpu")
    main(["config-example", "advdiff1d", "-o", str(tmp_path / "c.yaml")])
    cfg = yaml.safe_load((tmp_path / "c.yaml").read_text())
    cfg["domain"].update(episodes_per_regime=10, calibration_episodes=60)
    cfg["colony"]["n_agents"] = 2
    cfg["training"]["epochs"] = 2
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    d = create_domain("advdiff1d")
    ep = d.generate(1, 8, "diffusive", seed=99)
    torch.save({k: v[2:] for k, v in ep.items()}, tmp_path / "q.pt")
    torch.save({k: v[:2] for k, v in ep.items()}, tmp_path / "ctx.pt")
    torch.save(d.generate(12, 8, "diffusive", seed=8), tmp_path / "pac.pt")
    m, mb = str(tmp_path / "m.eho"), str(tmp_path / "mb.eho")
    main(["train", str(tmp_path / "c.yaml"), "-o", m])
    with pytest.raises(SystemExit, match="allow-pickle"):           # clear message, not a traceback
        main(["info", m])
    main(["memory", m, "--allow-pickle", "--steps", "20", "-o", mb, "--deployment"])
    capsys.readouterr()
    main(["predict", mb, str(tmp_path / "q.pt"), "--context", str(tmp_path / "ctx.pt"), "--bayes"])
    r = json.loads(capsys.readouterr().out)
    assert r["samples"] == 6 and r["composite_rule"] and 0 < r["p_context_sentinel"] <= 1
    main(["monitor", mb, str(tmp_path / "pac.pt")])
    v = json.loads(capsys.readouterr().out)
    assert len(v["patients"]) == 12 and {p["state"] for p in v["patients"]} <= {
        "compatible", "out_of_distribution", "insufficient_evidence"}
    main(["info", mb])
    assert json.loads(capsys.readouterr().out)["bayesian_memory"]["sentinel"]
