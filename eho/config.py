"""Declarative configuration of an EHO model: a YAML (or JSON) file describes the whole model.

Minimal example (configs/blood.yaml):

    name: hemotwin_t2d
    domain:
      name: blood                    # or "my_package.my_module:MyDomain"
      params: {n_points: 96}
      simulators:                    # one per "data source"; the agents are split among them
        - {simulator: quemada}
        - {simulator: carreau}
      regimes: [healthy, t2d]
    colony: {n_agents: 4}
    training: {epochs: 30}

Sections that are not written take the default values below.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from ._compat import SpanishAliases


@dataclass
class ConfigDomain(SpanishAliases):
    name: str = "blood"
    params: dict = field(default_factory=dict)            # common arguments of the domain
    simulators: list = field(default_factory=list)       # variants per source (colony diversity)
    regimes: list = field(default_factory=list)         # regimes to generate training data
    episodes_per_regime: int = 40
    samples_per_episode: int = 8
    validation_episodes: int = 6
    # own data instead of generating it: paths to .pt files in the format of domains/base.py
    training_data: list = field(default_factory=list)   # one path per simulator (or a single one)
    validation_data: str | None = None
    evolution_data: str | None = None                        # v0.9.3: episodes for expert selection
    calibration_data: str | None = None                      # v0.7: episodes for the LTT guarantee
    calibration_episodes: int = 60                           # if generated (one per patient counts)


@dataclass
class ConfigModel(SpanishAliases):
    d: int = 48
    n_slices: int = 12
    hopfield_steps: int = 3
    j_init: int = 4
    j_max: int = 12
    top_k: int = 2
    memory: str = "full"          # none | episodic | full
    d_val: int | None = None           # size of what is stored in memory (default: the scalars)
    novelty: str = "cosine"            # v0.7: cosine | resistance (Kirchhoff in the plasmodial memory)
    ecology: bool = True              # v0.7: False = experts with a fixed router (core ablation)
    succession: int = 0                  # v0.8: pioneer epochs without Lotka-Volterra or extinctions
    core: str = "hopfield"           # v0.10.2: hopfield | attention | shared_attention | none (ablations)
    # v0.10.4: base predictor of each agent. "eho" (default) or an operator from eho/operators.py:
    # fno | deeponet | transolver | mlp_per_point. The Bayesian memory, the certificate and the sentinel
    # work with any of them; propose() and incorporate() need the internal memory of the EHO.
    predictor: str = "eho"
    predictor_kwargs: dict = field(default_factory=dict)


@dataclass
class ConfigColony(SpanishAliases):
    n_agents: int = 4
    diverse: bool = True
    bootstrap: float = 0.8
    # architectures per agent (assigned cyclically); empty = those of eho/hive.py
    architectures: list = field(default_factory=list)
    quorum: float = 0.5
    coverage: float = 0.8             # fraction of known cases the colony must accept when predicting
    k_context: int = 2                # examples from the same episode used as context
    protocols: list = field(default_factory=list)   # v0.9.6: numbers of context measurements with their own
                                                     # certificate, e.g. [0, 1, 2, 5]; empty = only k_context
    absolute_tolerance: list | None = None   # v0.10: tolerance per output in physical units; if given,
                                              # a failure is mean_d(|error_d| / tolerance_d) > 1 and does not depend on
                                              # the scale estimated from the data
    joint_guarantee: bool = True     # v0.9.7: δ is split among the protocols (union bound); so
                                       # ALL certificates hold at once with probability ≥ 1 - δ
    prediction: str = "mean"          # v0.9.4: mean | winner | weighted (see RESULTS v0.9.4)
    calibration: str = "coverage"     # v0.7: coverage | ltt (finite-sample guarantee)
    risk: float = 0.1                # ltt: P(error > tolerance | accepted) ≤ risk ...
    delta: float = 0.1                 # ... with probability ≥ 1 - delta
    tolerance: float = 1.0            # in units of the colony scale


@dataclass
class ConfigTraining(SpanishAliases):
    epochs: int = 30
    lr: float = 2e-3
    episodes_per_batch: int = 4
    eco_warmup: int = 5
    rate: str = "constant"            # v0.9: constant | cosine (learning-rate decay)
    seed: int = 0
    device: str = "auto"          # auto | cpu | cuda | cuda:1 ...
    epoch_selection: str = "last"      # v0.11.1: last | oob (operator agents: epoch with the lowest loss on
                                       # their out-of-bag episodes, the ones bootstrap left out; needs bootstrap < 1)


@dataclass
class ConfigActive(SpanishAliases):
    budget: int = 4               # maximum simulations per round
    min_value: float = 0.0          # optional hard floor; with 0 the colony dynamics decides whether to stop
    use_error: bool = True            # v0.6: value = novelty OR recent inspection error
    scouts: int = 1              # if the colony abstains: exploration simulations per round
    inspection_threshold: float = 0.5     # c(x) below = neighborhood not yet inspected
    error_forgetting: float = 0.5          # weight kept by the errors recorded in earlier rounds
    anchor: float = 1e-2                # λ of the regularization against forgetting
    replay: int = 60               # old episodes replayed when learning the new ones
    finetune_epochs: int = 6
    lr_finetune: float = 1e-3
    # v0.8: stop by foraging and not by quorum (eho/foraging.py)
    recalibrate: bool = True            # v0.9.3: recalibrate the abstention after each incorporate()
    gain: str = "surprise"         # v0.10: surprise (error before learning) | measured (risk before and
                                       # after on a reference held out from what is incorporated)
    reference_fraction: float = 0.25  # measured: part of each batch held out as the campaign reference
    stopping: str = "mvt"                # quorum (v0.7) | mvt (marginal value + giving-up time)
    tau_campaign: float = 8.0           # mvt: campaign cost in simulations
    giving_up: int = 2                 # mvt: rounds without useful simulations before stopping
    n_min: int = 4                     # mvt: minimum simulations
    total_budget: int | None = 24  # global campaign cap (None = no cap); also sets the urgency σ(t)
    run_budget: int | None = None   # v0.9.5: cap on runs (conditions x simulators)
    cost_budget: float | None = None        # v0.9.5: cost cap (GPU hours or another unit)
    allow_repeated: bool = False   # v0.9.6: incorporating the same simulation twice is an error
    strict_budget: bool = True  # v0.9.4: incorporate() fails if the cap is exceeded
    ecology_in_finetune: bool = True    # v0.9.4: False = abundances frozen when incorporating
    gamma_min: float = 0.05            # minimum spontaneous discovery of the colony


@dataclass
class Config(SpanishAliases):
    name: str = "eho"
    domain: ConfigDomain = field(default_factory=ConfigDomain)
    model: ConfigModel = field(default_factory=ConfigModel)
    colony: ConfigColony = field(default_factory=ConfigColony)
    training: ConfigTraining = field(default_factory=ConfigTraining)
    active: ConfigActive = field(default_factory=ConfigActive)

    _SECTIONS = {"domain": ConfigDomain, "model": ConfigModel, "colony": ConfigColony,
                  "training": ConfigTraining, "active": ConfigActive}

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        from ._compat import translate
        d = translate(dict(d or {}))              # v0.11: Spanish keys and values of older configs
        kw = {"name": d.pop("name", "eho")}
        for sec, kind in cls._SECTIONS.items():
            sub = d.pop(sec, None) or {}
            valid = {f.name for f in fields(kind)}
            unknown = set(sub) - valid
            if unknown:
                raise KeyError(f"unknown keys in '{sec}': {sorted(unknown)}; valid: {sorted(valid)}")
            kw[sec] = kind(**sub)
        if d:
            raise KeyError(f"unknown sections: {sorted(d)}")
        return cls(**kw)

    @classmethod
    def from_file(cls, path) -> "Config":
        path = Path(path)
        txt = path.read_text(encoding="utf-8")
        if path.suffix in (".yaml", ".yml"):
            import yaml
            return cls.from_dict(yaml.safe_load(txt))
        return cls.from_dict(json.loads(txt))

    def a_dict(self) -> dict:
        return {"name": self.name, **{s: asdict(getattr(self, s)) for s in self._SECTIONS}}

    def save(self, path):
        path = Path(path)
        if path.suffix in (".yaml", ".yml"):
            import yaml
            path.write_text(yaml.safe_dump(self.a_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
        else:
            path.write_text(json.dumps(self.a_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
