"""EHO command line: generate, train, use and grow models.

    python -m eho domains
    python -m eho new-domain glucose                    # creates my_domains/glucose.py + configs/glucose.yaml
    python -m eho config-example blood -o configs/my.yaml
    python -m eho train configs/blood.yaml -o models/hemotwin.eho
    python -m eho info models/hemotwin.eho
    python -m eho evaluate models/hemotwin.eho test.pt
    python -m eho predict models/hemotwin.eho query.pt --context ctx.pt -o pred.pt
    python -m eho propose models/hemotwin.eho candidates.pt --budget 4
    python -m eho incorporate models/hemotwin.eho new.pt -o models/hemotwin_v2.eho

Bayesian memory (v0.10.4): personalize with 2-5 measurements, abstain with a guarantee, and monitor.

    python -m eho memory models/hemotwin.eho --allow-pickle -o models/hemotwin_mb.eho
    python -m eho predict models/hemotwin_mb.eho query.pt --context ctx.pt --bayes --allow-pickle
    python -m eho monitor models/hemotwin_mb.eho patients.pt --allow-pickle

The .pt files are dictionaries of tensors in the format of eho/domains/base.py.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.getcwd())          # for custom domains "package.module:Class"


def _load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)      # data: tensors only


def cmd_domains(a):
    from .domains import available_domains, REGISTRY
    for n in available_domains():
        cls = REGISTRY[n]
        print(f"{n:12s} d_point={cls.d_point} d_cond={cls.d_cond} fields={cls.n_fields} "
              f"scalars={cls.n_scalars} regimes={cls.regimes}")


def cmd_new_domain(a):
    from .domain_template import TEMPLATE, CONFIG
    name = a.name.lower()
    cls_name = "".join(p.capitalize() for p in name.split("_"))
    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "__init__.py").touch()
    py_file = folder / f"{name}.py"
    if py_file.exists() and not a.force:
        sys.exit(f"{py_file} already exists (use --force to replace it)")
    py_file.write_text(TEMPLATE.format(name=name, cls_name=cls_name), encoding="utf-8")
    Path("configs").mkdir(exist_ok=True)
    module = ".".join(folder.parts + (name,))
    cfg = Path("configs") / f"{name}.yaml"
    cfg.write_text(CONFIG.format(name=name, module=module, cls_name=cls_name), encoding="utf-8")
    print(f"created {py_file} and {cfg}\nnext: edit {py_file} and run\n"
          f"  python -m eho train {cfg} -o models/{name}.eho")


def cmd_config_example(a):
    from .config import Config
    from .domains import create_domain
    cfg = Config()
    cfg.name = a.domain
    cfg.domain.name = a.domain
    cfg.domain.regimes = list(create_domain(a.domain).regimes[:2])
    if a.output:
        cfg.save(a.output)
        print(f"written {a.output}")
    else:
        import yaml
        print(yaml.safe_dump(cfg.a_dict(), allow_unicode=True, sort_keys=False))


def cmd_train(a):
    from .twin import Twin
    from .config import Config
    cfg = Config.from_file(a.config)
    if a.device:
        cfg.training.device = a.device
    if a.epochs:
        cfg.training.epochs = a.epochs
    g = Twin(cfg).train()
    if a.test:
        print(json.dumps(g.evaluate(_load_pt(a.test)), indent=1))
    # v0.9.5: by default a checkpoint to RESUME is saved (it carries the replay data), because the
    # normal flow continues with `incorporate`. Since v0.9.4 a deployment file refuses to keep
    # learning, and the command line was saving deployment: `incorporate` had stopped working.
    mode = "deployment" if getattr(a, "deployment", False) else "resume"
    path = g.save(a.output or f"models/{cfg.name}.eho", mode=mode)
    print(f"model saved to {path} (mode {mode})")
    if mode == "resume":
        print("To use it with info, predict, propose or incorporate, add --allow-pickle (it is your own file).")
    if mode == "resume":
        print("WARNING: this file contains the training data. To share it, use --deployment.")


def _twin(path, device=None, allow_pickle=False):
    from .twin import Twin
    return Twin.load(path, device, allow_pickle=allow_pickle)


def cmd_info(a):
    g = _twin(a.model, "cpu", getattr(a, "allow_pickle", False))
    r = g.summary()
    mb = getattr(g, "mem_bayes", None)
    r["bayesian_memory"] = None if mb is None else {
        "kind": type(mb).__name__, "rank": mb.r,
        "certificates": {str(k): {"signal": c.signal, "composite": c.sentinel is not None,
                                  "certificate": bool(c.info.get("certificate", False)),
                                  "calibration_coverage": c.info.get("calibration_coverage")}
                         for k, c in (getattr(g, "cert_bayes", None) or {}).items()},
        "sentinel": getattr(g, "bayes_sentinel", None) is not None}
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))


def cmd_evaluate(a):
    g = _twin(a.model, a.device, getattr(a, "allow_pickle", False))
    data = _load_pt(a.data)
    print(json.dumps({"agents": g.evaluate(data, a.k), "collective": g.evaluate_collective(data, a.k)}, indent=1))


def cmd_predict(a):
    g = _twin(a.model, a.device, getattr(a, "allow_pickle", False))
    if a.bayes:
        r = g.predict_bayes(_load_pt(a.query), _load_pt(a.context) if a.context else None)
        if a.output:
            torch.save({k: v for k, v in r.items() if torch.is_tensor(v)}, a.output)
        print(json.dumps({"samples": int(r["accepted"].numel()), "n_accepted": int(r["accepted"].sum()),
                          "certificate": r["certificate"], "composite_rule": r["composite"],
                          "p_context_sentinel": r["p_context_sentinel"],
                          "scalars": r["scalars"][: a.show].tolist(),
                          "std": r["std"][: a.show].tolist(),
                          "accepted": r["accepted"][: a.show].tolist()}, indent=1))
        return
    r = g.predict(_load_pt(a.query), _load_pt(a.context) if a.context else None)
    if a.output:
        torch.save({k: v for k, v in r.items() if torch.is_tensor(v)}, a.output)   # v0.12.2: readable with weights_only=True
    print(json.dumps({"samples": int(r["accepted"].numel()),
                      "accepted_by_colony": int(r["accepted"].sum()),
                      "scalars": r["scalars"][: a.show].tolist(),
                      "accepted": r["accepted"][: a.show].tolist()}, indent=1))


def cmd_propose(a):
    g = _twin(a.model, a.device, getattr(a, "allow_pickle", False))
    chosen = g.propose(_load_pt(a.candidates), a.budget)
    print(json.dumps({"chosen": chosen,
                      "message": "nothing is worth simulating" if not chosen else f"{len(chosen)} to simulate"},
                     ensure_ascii=False, indent=1))


def cmd_memory(a):
    """Fits the Bayesian memory, its certificate (by default, composite rule with the context signal)
    and its sentinel. Needs the training data: a file saved in resume mode."""
    g = _twin(a.model, a.device, getattr(a, "allow_pickle", False))
    g.fit_bayesian_memory(r=a.rank, steps=a.steps)
    info = g.calibrate_bayes(signal=a.signal, composite=not a.simple, alpha_sentinel=a.alpha)
    g.calibrate_bayes_sentinel(alpha=a.alpha, score=a.sentinel_score)
    mode = "deployment" if a.deployment else "resume"
    path = g.save(a.output or a.model, mode=mode)
    print(json.dumps({"memory": type(g.mem_bayes).__name__, "signal": a.signal, "composite": not a.simple,
                      "sentinel_score": a.sentinel_score,
                      "certificates": {str(k): {c: v.get(c) for c in ("certificate", "calibration_coverage",
                                                                    "failure_rate_without_abstention")}
                                       for k, v in info.items()},
                      "saved": str(path), "mode": mode}, ensure_ascii=False, indent=1))


def cmd_monitor(a):
    g = _twin(a.model, a.device, getattr(a, "allow_pickle", False))
    v = g.monitor_bayes(_load_pt(a.data))
    print(json.dumps({"patients": [{"episode": int(e), "state": s, "p_value": float(p)}
                                    for e, s, p in zip(v["episodes"], v["states"], v["p_value"])]},
                     ensure_ascii=False, indent=1))


def cmd_incorporate(a):
    g = _twin(a.model, a.device, getattr(a, "allow_pickle", False))
    if a.replay:
        g.training_data = [_load_pt(p) for p in a.replay]
    g.incorporate(_load_pt(a.new_data))
    mode = "deployment" if getattr(a, "deployment", False) else "resume"
    print(f"model updated in {g.save(a.output or a.model, mode=mode)} (mode {mode})")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m eho", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("domains", help="list the registered domains"); s.set_defaults(f=cmd_domains)
    s = sub.add_parser("new-domain", help="create the template of a new domain and its configuration")
    s.add_argument("name"); s.add_argument("--folder", default="my_domains")
    s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_new_domain)
    s = sub.add_parser("config-example", help="write a configuration with all the default values")
    s.add_argument("domain"); s.add_argument("-o", "--output"); s.set_defaults(f=cmd_config_example)
    s = sub.add_parser("train", help="generate and train a model from a configuration")
    s.add_argument("config"); s.add_argument("-o", "--output"); s.add_argument("--device")
    s.add_argument("--epochs", type=int); s.add_argument("--test", help=".pt data to evaluate at the end")
    s.add_argument("--deployment", action="store_true",
                   help="save for inference only (no data; it will not be able to keep learning or fit the memory)")
    s.set_defaults(f=cmd_train)
    for name, fn, help_text in [("info", cmd_info, "model summary"),
                              ("evaluate", cmd_evaluate, "error with k context examples"),
                              ("predict", cmd_predict, "collective prediction with abstention"),
                              ("propose", cmd_propose, "which cases are worth simulating or measuring"),
                              ("incorporate", cmd_incorporate, "learn new cases without forgetting"),
                              ("memory", cmd_memory, "fit Bayesian memory, certificate and sentinel"),
                              ("monitor", cmd_monitor, "state of each patient according to the Bayesian sentinel")]:
        s = sub.add_parser(name, help=help_text)
        s.add_argument("model")
        s.add_argument("--device")
        s.add_argument("--allow-pickle", action="store_true",
                       help="load a training checkpoint (pickle). Only your own files: "
                            "someone else's pickle can execute code")
        if name == "evaluate":
            s.add_argument("data"); s.add_argument("-k", type=int, default=2)
        if name == "predict":
            s.add_argument("query"); s.add_argument("--context"); s.add_argument("-o", "--output")
            s.add_argument("--show", type=int, default=5)
            s.add_argument("--bayes", action="store_true",
                           help="use the Bayesian memory (with its SD and its certificate) instead of the colony")
        if name == "memory":
            s.add_argument("-o", "--output"); s.add_argument("--rank", type=int, default=4)
            s.add_argument("--steps", type=int, default=400)
            s.add_argument("--signal", default="bayes+context",
                           choices=["bayes", "bayes+ensemble", "bayes+context", "bayes+ensemble+context"])
            s.add_argument("--simple", action="store_true", help="certificate without the sentinel gate")
            s.add_argument("--alpha", type=float, default=0.1, help="sentinel false alarms")
            s.add_argument("--sentinel-score", default="scalars",
                           choices=["scalars", "fields", "scalars+fields", "latent", "all"],
                           help="what the patient sentinel tests (v0.12.1; 'all' = residuals and latent state)")
            s.add_argument("--deployment", action="store_true", help="save for inference only")
        if name == "monitor":
            s.add_argument("data")
        if name == "propose":
            s.add_argument("candidates"); s.add_argument("--budget", type=int)
        if name == "incorporate":
            s.add_argument("new_data"); s.add_argument("-o", "--output")
            s.add_argument("--replay", nargs="*", help="original training data to replay")
        if name == "incorporate":
            s.add_argument("--deployment", action="store_true",
                           help="save for inference only (no data; it will not be able to keep learning)")
        s.set_defaults(f=fn)
    from ._compat import translate_argv
    a = p.parse_args(translate_argv(sys.argv[1:] if argv is None else list(argv)))   # v0.11: old Spanish commands
    try:
        a.f(a)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        if os.environ.get("EHO_DEBUG"):
            raise
        msg = str(e)
        if "safe format" in msg:
            msg += " From the command line: add --allow-pickle."
        sys.exit(f"error: {msg}  (EHO_DEBUG=1 shows the details)")


if __name__ == "__main__":
    main()
