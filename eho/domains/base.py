"""Domain interface: the only thing you have to write to apply the EHO to another problem.

A domain generates (or loads) data organized in EPISODES: an episode shares hidden
parameters (a patient, a fluid, a material) and contains several samples measured under
different visible conditions. In this way the model learns to adapt with few examples.

Format of a dataset (dictionary of tensors):
    points   [B, N, d_point]   input tokens (particles, mesh nodes, time steps...)
    cond     [B, d_cond]       VISIBLE conditions
    fields   [B, N, n_fields]  per-token output (optional: n_fields can be 0)
    scalars  [B, n_scalars]    global output
    episode  [B]               episode identifier
    + extra keys used by the domain's expert (e.g. "gdot")
"""
import importlib
import torch
from .._compat import SpanishAliases

# Domain registry: the name written in the configuration file -> the class.
REGISTRY: dict[str, type] = {}


def register_domain(name: str):
    """Decorator: @register_domain("my_disease") on a subclass of Domain."""
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


def create_domain(name: str, **params):
    """Creates a domain by registered name or by path "package.module:Class" (your own domains
    outside this repo, without touching the EHO code)."""
    from .._compat import translate_name, MODULES
    if ":" in name:
        mod, cls = name.split(":")
        mod, cls = MODULES.get(mod, mod), translate_name(cls)
        return getattr(importlib.import_module(mod), cls)(**params)
    name = translate_name(name)                  # v0.11: "sangre" -> "blood"
    if name not in REGISTRY:
        raise KeyError(f"domain '{name}' not registered; available: {sorted(REGISTRY)}")
    return REGISTRY[name](**params)


def available_domains():
    return sorted(REGISTRY)


class Domain(SpanishAliases):
    name = "base"
    d_point = 3
    d_cond = 1
    n_fields = 1
    n_scalars = 1
    expert = "generic"      # "generic" or a name the core knows how to build ("blood")
    extra_key = None          # batch key the expert receives as `extra`
    regimes: list[str] = []
    regular_mesh = False     # v0.10.2: True if the tokens are a uniform, periodic 1D mesh, in order
                              # (required by spectral operators such as FNO)

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        gen = cls.__dict__.get("generate")
        if gen is not None and not getattr(gen, "__eho_compat__", False):
            from .._compat import translate_name

            def generate(self, n_episodes, per_episode, regime, *args, **kwargs):
                return gen(self, n_episodes, per_episode, translate_name(regime), *args, **kwargs)
            generate.__doc__, generate.__name__, generate.__eho_compat__ = gen.__doc__, "generate", True
            cls.generate = generate                   # v0.11: old regime names ("sano") still work

    def generate(self, n_episodes: int, per_episode: int, regime: str, seed: int = 0) -> dict:
        raise NotImplementedError

    def memory_values(self, batch: dict) -> torch.Tensor:
        """Observed outcomes that are stored in memory (by default, the scalars)."""
        return batch["scalars"]

    def postprocess(self, scalars: torch.Tensor) -> torch.Tensor:
        """Domain constraints on the global outputs (by default, none)."""
        return scalars


def concat(*dss):
    out = {}
    offset = 0
    for d in dss:
        for k, v in d.items():
            v = v + offset if k == "episode" else v
            out.setdefault(k, []).append(v)
        offset = int(out["episode"][-1].max()) + 1
    return {k: torch.cat(v) for k, v in out.items()}


def subset(ds, idx):
    return {k: v[idx] for k, v in ds.items()}


def split_episodes(ds, k_context: int, seed: int = 0):
    """Splits each episode into context (k_context samples) and query (the rest)."""
    g = torch.Generator().manual_seed(seed)
    ctx, qry = [], []
    for e in ds["episode"].unique():
        idx = torch.nonzero(ds["episode"] == e).flatten()
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        ctx.append(idx[:k_context])
        qry.append(idx[k_context:])
    return torch.cat(ctx), torch.cat(qry)


def episode_hashes(ds) -> set:
    """Fingerprint of each episode (inputs and conditions), to check that two splits do not
    share physically identical episodes even if they have different identifiers (v0.9.4)."""
    import hashlib
    out = set()
    for e in ds["episode"].unique():
        m = ds["episode"] == e
        # v0.9.5: invariant to sample order. The fingerprint of each sample is computed, they are
        # sorted and summarized; the same episode with its rows in another order gives the same fingerprint.
        P, C = ds["points"][m].contiguous().numpy(), ds["cond"][m].contiguous().numpy()
        rows = sorted(hashlib.sha1(P[i].tobytes() + C[i].tobytes()).hexdigest() for i in range(P.shape[0]))
        out.add(hashlib.sha1("".join(rows).encode()).hexdigest())
    return out


def sample_hashes(ds) -> set:
    """Fingerprint of each SAMPLE: also detects episodes that share only part of their observations."""
    import hashlib
    P, C = ds["points"].contiguous().numpy(), ds["cond"].contiguous().numpy()
    return {hashlib.sha1(P[i].tobytes() + C[i].tobytes()).hexdigest() for i in range(P.shape[0])}


def assert_disjoint(a, b, name="splits"):
    common = episode_hashes(a) & episode_hashes(b)
    if common:
        raise ValueError(f"{name}: {len(common)} identical episodes in both splits")
    samples = sample_hashes(a) & sample_hashes(b)
    if samples:
        raise ValueError(f"{name}: {len(samples)} identical samples in both splits")
