"""Backward compatibility with the Spanish names used up to v0.10.4.

v0.11.0 translated the whole package to English. Everything written against the old names keeps working:

- modules (``eho.gemelo``, ``eho.dominios.sangre``, ...): thin modules that forward to the new ones;
- classes, functions and methods (``Gemelo``, ``g.calibrar_bayes(senal=...)``): attribute lookup falls
  back from the Spanish name to the English one, and Spanish keyword arguments and values are translated;
- result dictionaries (``r["escalares"]``): ``BilingualDict`` answers the old keys too;
- configuration files and dicts (``colmena: {n_agentes: 4}``, ``dominio: {nombre: sangre}``);
- saved models (safe format and pickle checkpoints) written by older versions;
- command line commands and options (``python -m eho entrenar ... --permitir-pickle``);
- environment variables (``EHO_HILOS``, ``EHO_AGENTES``, ...).

The map lives in ``aliases_es.json`` (Spanish -> English).
"""
from __future__ import annotations

import functools
import importlib
import json
import os
import pickle
import re
from pathlib import Path

ES2EN: dict[str, str] = json.loads((Path(__file__).with_name("aliases_es.json")).read_text(encoding="utf-8"))
ES2EN.update({"eho-seguro-1": "eho-safe-1", "seguro": "safe", "reanudar": "resume", "despliegue": "deployment",
              "fuera_de_dominio": "out_of_distribution", "evidencia_insuficiente": "insufficient_evidence"})

# Old module paths -> new ones (used by the forwarding modules and by the pickle loader).
MODULES = {
    "eho.gemelo": "eho.twin", "eho.centinela": "eho.sentinel", "eho.forrajeo": "eho.foraging",
    "eho.memoria_bayes": "eho.bayes_memory", "eho.mezcla": "eho.mixture", "eho.operadores": "eho.operators",
    "eho.persistencia": "eho.persistence", "eho.plantilla_dominio": "eho.domain_template",
    "eho.preregistro": "eho.preregistration", "eho.procedencia": "eho.provenance",
    "eho.sistema_bayes": "eho.bayes_system", "eho.dominios": "eho.domains",
    "eho.dominios.base": "eho.domains.base", "eho.dominios.sangre": "eho.domains.blood",
    "eho.dominios.edp1d": "eho.domains.advdiff1d", "eho.dominios.burgers1d": "eho.domains.burgers1d",
    "eho.dominios.pdebench": "eho.domains.pdebench", "eho.dominios.archivo": "eho.domains.from_file",
}

ENV = {"EHO_HILOS": "EHO_THREADS", "EHO_AGENTES": "EHO_AGENTS", "EHO_RESULTADOS": "EHO_RESULTS",
       "EHO_TASA": "EHO_RATE", "EHO_AGOTA": "EHO_EXHAUST", "EHO_DEFINITIVO": "EHO_DEFINITIVE"}

CLI = {"dominios": "domains", "nuevo-dominio": "new-domain", "config-ejemplo": "config-example",
       "entrenar": "train", "evaluar": "evaluate", "predecir": "predict", "proponer": "propose",
       "incorporar": "incorporate", "memoria": "memory", "vigilar": "monitor",
       "--permitir-pickle": "--allow-pickle", "--despliegue": "--deployment", "--salida": "--output",
       "--dispositivo": "--device", "--epocas": "--epochs", "--prueba": "--test", "--contexto": "--context",
       "--mostrar": "--show", "--rango": "--rank", "--pasos": "--steps", "--senal": "--signal",
       "--presupuesto": "--budget", "--repaso": "--replay", "--carpeta": "--folder", "--forzar": "--force"}


def copy_old_env() -> None:
    """EHO_HILOS=4 still works: copy each old variable to its new name unless the new one is set."""
    for old, new in ENV.items():
        if old in os.environ and new not in os.environ:
            os.environ[new] = os.environ[old]


def translate_name(name):
    if not isinstance(name, str):
        return name
    if name in ES2EN:
        return ES2EN[name]
    if "+" in name:                                      # signals: "bayes+contexto"
        return "+".join(ES2EN.get(p, p) for p in name.split("+"))
    if "." in name and re.fullmatch(r"[A-Za-z_][\w.]*", name):   # state_dict keys: "rama.0.weight"
        return ".".join(ES2EN.get(p, p) for p in name.split("."))
    return name


def translate(obj):
    """Recursively translate dict keys and string values written with the Spanish names."""
    if isinstance(obj, BilingualDict):
        return obj
    if isinstance(obj, dict):
        return type(obj)((translate_name(k), translate(v)) for k, v in obj.items()) \
            if type(obj) is not dict else {translate_name(k): translate(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [translate(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(translate(x) for x in obj)
    if isinstance(obj, str):
        return translate_name(obj)
    return obj


def is_safe_format(state) -> bool:
    """True for files in the safe (tensors + JSON) format, including the Spanish one of v0.9.6-v0.10.4."""
    if not isinstance(state, dict):
        return False
    fmt = state.get("format", state.get("formato", ""))
    return isinstance(fmt, str) and fmt.startswith(("eho-safe", "eho-seguro"))


def translate_json(text: str):
    return translate(json.loads(text))


class BilingualDict(dict):
    """A result dict that also answers the Spanish keys of earlier versions (r["escalares"])."""

    def __missing__(self, key):
        en = ES2EN.get(key)
        if en is not None and dict.__contains__(self, en):
            return dict.__getitem__(self, en)
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return dict.__contains__(self, key) or dict.__contains__(self, ES2EN.get(key, key))


def _wrap_result(r):
    # v0.12.2: datasets (they have "episode") are returned as plain dicts, so that torch.save / torch.load with
    # weights_only=True (the default since torch 2.6) round-trips them
    if type(r) is dict and "episode" not in r:
        return BilingualDict(r)
    return r


def _translate_call(fn):
    """Accept Spanish keyword names and values; return BilingualDict for dict results."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if kwargs:
            kwargs = {ES2EN.get(k, k): (translate_name(v) if isinstance(v, str) else v) for k, v in kwargs.items()}
        args = tuple(translate_name(a) if isinstance(a, str) and (a in ES2EN or "+" in a) else a for a in args)
        return _wrap_result(fn(*args, **kwargs))
    wrapper.__eho_compat__ = True
    return wrapper


class _AliasMeta(type):
    """Class-level lookups (Config.desde_dict, Twin.cargar) fall back to the English name."""

    def __getattr__(cls, name):
        en = ES2EN.get(name)
        if en is not None and en != name:
            return getattr(cls, en)
        raise AttributeError(f"type object {cls.__name__!r} has no attribute {name!r}")


class SpanishAliases(metaclass=_AliasMeta):
    """Mixin: old attribute and method names resolve to the English ones; old pickles restore."""

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)            # nn.Module looks up parameters and submodules here
        except AttributeError:
            pass
        en = ES2EN.get(name)
        if en is not None and en != name:
            return getattr(self, en)
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")


def public_api(cls):
    """Class decorator: Spanish keyword arguments/values in public methods, bilingual result dicts."""
    for name, attr in list(vars(cls).items()):
        if name.startswith("_"):
            continue
        if isinstance(attr, classmethod):
            setattr(cls, name, classmethod(_translate_call(attr.__func__)))
        elif isinstance(attr, staticmethod):
            setattr(cls, name, staticmethod(_translate_call(attr.__func__)))
        elif callable(attr) and not isinstance(attr, type):
            setattr(cls, name, _translate_call(attr))
    return cls


def forward_module(old_name: str, new_name: str, namespace: dict) -> None:
    """Make the module ``old_name`` (whose globals are ``namespace``) forward to ``new_name``."""
    new = importlib.import_module(new_name)
    for k, v in vars(new).items():
        if not k.startswith("__"):
            namespace[k] = v

    def __getattr__(name):
        return getattr(new, ES2EN.get(name, name))
    namespace["__getattr__"] = __getattr__
    namespace["__doc__"] = f"Deprecated alias of {new_name} (Spanish name used up to v0.10.4)."


def translate_argv(argv):
    """Old command line words -> new ones (python -m eho entrenar ... --permitir-pickle)."""
    out = []
    for a in argv:
        if a.startswith("--") and "=" in a:
            k, v = a.split("=", 1)
            out.append(CLI.get(k, k) + "=" + v)
        else:
            out.append(CLI.get(a, a))
    return out


# ------------------------------------------------------------------ old pickle checkpoints
class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module = MODULES.get(module, module)
        if module.startswith("eho"):
            name = ES2EN.get(name, name)
        return super().find_class(module, name)


class pickle_module:                                     # what torch.load(pickle_module=...) expects
    Unpickler = _Unpickler
    load = staticmethod(lambda f, **kw: _Unpickler(f, **kw).load())
    __name__ = "eho._compat.pickle_module"


def translate_objects(obj, _seen=None):
    """After unpickling an old checkpoint: rename Spanish attributes of every eho object in place."""
    _seen = set() if _seen is None else _seen
    if id(obj) in _seen:
        return obj
    _seen.add(id(obj))
    if isinstance(obj, dict):
        items = list(obj.items())
        if any(isinstance(k, str) and translate_name(k) != k for k, _ in items) and type(obj) is dict:
            obj.clear()
            obj.update({translate_name(k): v for k, v in items})
        for v in list(obj.values()):
            translate_objects(v, _seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            translate_objects(v, _seen)
    elif type(obj).__module__.startswith("eho") and hasattr(obj, "__dict__"):
        d = obj.__dict__
        for k in list(d):
            en = translate_name(k)
            if en != k and en not in d:
                d[en] = d.pop(k)
        for key in ("_modules", "_parameters", "_buffers"):     # submodules of nn.Module
            sub = d.get(key)
            if isinstance(sub, dict):
                new = {translate_name(k): v for k, v in sub.items()}
                sub.clear()
                sub.update(new)
        for k, v in list(d.items()):
            if isinstance(v, str):
                d[k] = translate_name(v)                     # e.g. signal "bayes+contexto"
            else:
                translate_objects(v, _seen)
    return obj
