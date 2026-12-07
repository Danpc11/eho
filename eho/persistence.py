"""SAFE deployment format (v0.9.6).

Up to v0.9.5 every .eho file was a pickle (torch.save of Python objects): loading someone else's file could
execute code. The deployment file now contains ONLY tensors, numbers and JSON text, and is read with
torch.load(weights_only=True), which does not execute code. It carries what is needed to predict and abstain:
    - configuration (JSON), construction arguments of each agent (JSON) and its complete state_dict
    - calibrated predictor (scale, τ, threshold, mode, LTT certificate), context protocol
    - campaign counters and stopping rule (for information)
It does not carry patient data, validation data, or the value-of-simulation estimator: a deployment model
predicts, but does not propose simulations or keep learning. For that there is mode="resume", which is still
a pickle because it stores campaign data and objects: use it only in your own environment.
"""
import json
from dataclasses import asdict

import torch

FORMAT = "eho-safe-1"          # "eho-seguro-1" up to v0.10.4 (still read)


def _exact_load(model, state):
    """Loads a complete state_dict, first adjusting the size of variable-size buffers and parameters
    (plasmodial memory, novelty map). Strict: no key may be missing or extra."""
    own = model.state_dict()
    missing, extra = set(own) - set(state), set(state) - set(own)
    if missing or extra:
        raise RuntimeError(f"incompatible state: missing {sorted(missing)[:4]}, unexpected {sorted(extra)[:4]}")
    for k, v in state.items():
        if own[k].shape != v.shape:
            *path, name = k.split(".")
            mod = model
            for r in path:
                mod = getattr(mod, r)
            if name in mod._parameters:
                mod._parameters[name] = torch.nn.Parameter(torch.zeros_like(v))
            elif name in mod._buffers:
                mod._buffers[name] = torch.zeros_like(v)
            else:
                raise RuntimeError(f"cannot resize {k}")
    model.load_state_dict(state, strict=True)
    return model


def _dump_mb(g):
    mb = getattr(g, "mem_bayes", None)
    if mb is None:
        return {}
    from .sentinel import agents_fingerprint
    if getattr(g, "_bayes_mem_fingerprint", None) != agents_fingerprint(g.agents):
        return {}                                   # fitted with other agents: not exported
    from .bayes_memory import BayesianFieldMemory
    out = {"d_feat": mb.f_mu.numel(), "n_out": mb.n_out, "r": mb.r, "hidden": mb.jnet[0].out_features,
           "state": {k: v.detach().cpu().clone() for k, v in mb.state_dict().items()}}
    if isinstance(mb, BayesianFieldMemory):                 # v0.10.4: field memory
        out.update(kind="fields", d_tok=mb.t_mu.numel(), n_fields=mb.n_fields,
                   observation=getattr(mb, "observation", "independent"))   # v0.12.2
    # v0.10.4: the memory's certificate and sentinel (only tensors, numbers and JSON)
    out["certificates"] = {str(k): c.to_state() for k, c in (getattr(g, "cert_bayes", None) or {}).items()}
    cb = getattr(g, "bayes_sentinel", None)
    out["sentinel"] = cb.to_state() if cb is not None else {}
    h = getattr(g, "_bayes_mem_hashes", None)          # v0.12.2: what the memory was fitted on (JSON)
    if h:
        import json
        out["fit_hashes_json"] = json.dumps([sorted(h[0]), sorted(h[1])])
    return out


def export_state(g, path, version):
    from .operators import Operator
    agents = []
    for m in g.agents:
        if isinstance(m, Operator):                     # v0.10.4: base predictor that is not the EHO
            agents.append({"operator": m.name, "kwargs_json": json.dumps(getattr(m, "init_kwargs", {})),
                            "n_sensors": int(getattr(m, "n_sensors", 0) or 0),
                            "domain": int(getattr(m, "domain_index", 0)),
                            "info_json": json.dumps(getattr(m, "hive_info", {})),
                            "state": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}})
            continue
        if not hasattr(m, "init_kwargs"):
            raise RuntimeError("This model was trained with a version earlier than 0.9.6 and does not record how "
                               "each agent was built; save it with format='pickle' or retrain it.")
        agents.append({"kwargs_json": json.dumps(m.init_kwargs), "domain": int(getattr(m, "domain_index", 0)),
                        "experts": len(m.moe.experts), "info_json": json.dumps(getattr(m, "hive_info", {})),
                        "state": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}})
    def dump(pr):
        return {"fail_scale": pr.fail_scale if getattr(pr, "fail_scale", None) is not None else torch.zeros(0),
                "scale": pr.scale.detach().cpu(), "tau": pr.tau if pr.tau is not None else torch.zeros(0),
                "threshold": float(pr.threshold), "mode": getattr(pr, "mode", "mean"),
                "method": getattr(pr, "method", "coverage"),
                "ltt_info_json": json.dumps(getattr(pr, "ltt_info", {})),
                "extra_json": json.dumps({k: getattr(pr, k) for k in ("risk", "delta", "tolerance") if hasattr(pr, k)})}
    predictor = dump(g.predictor)
    predictors = {str(k): dump(p) for k, p in (getattr(g, "predictors", None) or {}).items()}
    stopping = getattr(g, "stopping", None)
    campaign = {"simulations_used": getattr(g, "_simulations_used", 0), "runs": getattr(g, "_runs", 0),
               "cost": getattr(g, "_cost", 0.0), "calibration_current": getattr(g, "calibration_current", True),
               "stopping": asdict(stopping) if stopping is not None else None}
    from .sentinel import agents_fingerprint
    state = {"format": FORMAT, "version": version, "config_json": json.dumps(g.cfg.a_dict()),
              # v0.9.7: integrity fingerprint; binds the certificate to these exact agents
              "fingerprint": agents_fingerprint(g.agents),
              "agents": agents, "predictor": predictor, "predictors": predictors,
              "registry_json": json.dumps(getattr(g, "registry", [])),
              # v0.10.1: the Bayesian memory travels with the deployment model (only tensors and numbers)
              "mem_bayes": _dump_mb(g), "scale": g.scale.detach().cpu(),
              "protocol_json": json.dumps(getattr(g, "protocol", None)),
              "history_json": json.dumps(g.history), "campaign_json": json.dumps(campaign)}
    torch.save(state, path)
    return path


def import_state(cls, state, device=None):
    from ._compat import translate, translate_json
    state = translate(state)                  # v0.11: files written with the Spanish keys (v0.9.6-v0.10.4)
    from .config import Config
    from .central import EHOCentral
    from .colony import ColonyPredictor
    from .foraging import StoppingRule
    cfg = Config.from_dict(translate_json(state["config_json"]))
    if device:
        cfg.training.device = device
    g = cls(cfg)
    from .operators import OPERATORS, DeepONet
    for a in state["agents"]:
        if "operator" in a:                               # v0.10.4
            dom = g.domains[a["domain"] % len(g.domains)]
            m = OPERATORS[a["operator"]](dom, **translate_json(a["kwargs_json"]))
            if isinstance(m, DeepONet) and m.mesh:
                m.build_branch(int(a["n_sensors"]))
            _exact_load(m, a["state"])
            m.init_kwargs, m.domain_index, m.hive_info = translate_json(a["kwargs_json"]), a["domain"], translate_json(a["info_json"])
            g.agents.append(m.to(g.device).eval())
            continue
        kw = translate_json(a["kwargs_json"])
        kw["j_max"] = int(a["experts"])                       # if it was compacted, there are fewer experts
        kw["j_init"] = min(int(kw.get("j_init", 4)), kw["j_max"])
        m = EHOCentral(g.domains[a["domain"] % len(g.domains)], **kw)
        _exact_load(m, a["state"])
        m.init_kwargs, m.domain_index, m.hive_info = kw, a["domain"], translate_json(a["info_json"])
        g.agents.append(m.to(g.device).eval())
    def read(p):
        pr = ColonyPredictor(p["scale"], mode=p["mode"])
        pr.tau = p["tau"] if p["tau"].numel() else None
        fs = p.get("fail_scale")
        pr.fail_scale = fs if fs is not None and fs.numel() else None
        pr.threshold, pr.method = p["threshold"], p["method"]
        pr.ltt_info = translate_json(p["ltt_info_json"])
        for k, v in translate_json(p["extra_json"]).items():
            setattr(pr, k, v)
        return pr
    from .sentinel import agents_fingerprint
    if "fingerprint" in state and agents_fingerprint(g.agents) != state["fingerprint"]:
        raise RuntimeError("The file fails the integrity check: the restored agents do not "
                           "match the ones that were exported (damaged or modified file). This detects "
                           "corruption, not deliberate tampering: that would require a digital signature.")
    g.predictor, g.scale = read(state["predictor"]), state["scale"]
    g.predictors = {int(k): read(p) for k, p in state.get("predictors", {}).items()}
    g.registry = translate_json(state.get("registry_json", "[]"))
    mb = state.get("mem_bayes")
    if mb:
        from .bayes_memory import BayesianMemory, BayesianFieldMemory
        from .bayes_system import BayesCertificate, BayesSentinel
        if mb.get("kind") == "fields":
            m = BayesianFieldMemory(int(mb["d_feat"]), int(mb["n_out"]), int(mb["d_tok"]), int(mb["n_fields"]),
                                       int(mb["r"]), int(mb["hidden"]))
        else:
            m = BayesianMemory(int(mb["d_feat"]), int(mb["n_out"]), int(mb["r"]), int(mb["hidden"]))
        m.load_state_dict(mb["state"], strict=True)
        if mb.get("observation", "independent") != "independent":
            m.observation = str(mb["observation"])
        g.mem_bayes, g._bayes_mem_fingerprint = m.eval(), state["fingerprint"]
        if mb.get("fit_hashes_json"):
            import json
            h = json.loads(mb["fit_hashes_json"])
            g._bayes_mem_hashes = (set(h[0]), set(h[1]))
        g.cert_bayes = {int(k): BayesCertificate.from_state(c) for k, c in mb.get("certificates", {}).items()}
        g.bayes_sentinel = BayesSentinel.from_state(mb["sentinel"]) if mb.get("sentinel") else None
        from .bayes_system import rebind_legacy_fingerprints        # files written up to v0.10.4
        rebind_legacy_fingerprints(g.agents, g.mem_bayes, g.cert_bayes.values(), g.bayes_sentinel)
    prot = translate_json(state["protocol_json"])
    if prot is not None:
        g.protocol = prot
    g.history = translate_json(state["history_json"])
    c = translate_json(state["campaign_json"])
    g._simulations_used, g._runs, g._cost = c["simulations_used"], c["runs"], c["cost"]
    g.calibration_current = c["calibration_current"]
    g.stopping = StoppingRule(**c["stopping"]) if c["stopping"] else None
    g.value, g.validation, g.training_data = None, None, None
    g.deployment_only = True
    return g
