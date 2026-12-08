"""EHO Twin: the piece that GENERATES and uses models from a configuration.

    from eho import Twin
    g = Twin.from_config("configs/blood.yaml")
    g.train()                             # generates or loads data, trains the colony and calibrates it
    r = g.predict(query, context)         # collective prediction with abstention
    chosen = g.propose(candidates)        # what to simulate (or measure) next; may be "nothing"
    g.incorporate(new_data)               # learns the new without forgetting the old
    g.save("models/hemotwin.eho")
    g = Twin.load("models/hemotwin.eho")

The three modules of the framework are assembled here:
    central AI   EHOCentral (eho/central.py), one per agent
    memory       episodic + long-term neural + plasmodial (eho/memory)
    colony       collective decisions to predict and to choose what to simulate (eho/colony)
The domain (blood, advection-diffusion, or a new one) enters only through the configuration.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import torch

from . import default_device
from .config import Config
from .domains.base import create_domain, concat, subset
from .hive import build_hive, predict_with_inspection
from .train_central import fit_central, evaluate_fewshot
from .colony import BeeColony, ColonyPredictor, colony_select, urgency_sigma
from .foraging import StoppingRule
from .active import SimulationValue
from ._compat import SpanishAliases, public_api

VERSION = "0.12.2"


def _device(name: str):
    if name == "auto":
        return default_device()
    return torch.device(name)


@public_api
class Twin(SpanishAliases):
    def __init__(self, cfg: Config, agents=None):
        self.cfg = cfg
        self.domains = self._create_domains()
        self.agents = agents or []
        self.training_data = None      # per simulator; used for replay (not saved by default)
        self.validation = None
        self.predictor = None
        self.value = None
        self.scale = None
        self.history = []

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg) -> "Twin":
        if not isinstance(cfg, Config):
            cfg = Config.from_dict(cfg) if isinstance(cfg, dict) else Config.from_file(cfg)
        return cls(cfg)

    def _create_domains(self):
        dc = self.cfg.domain
        variants = dc.simulators or [{}]
        return [create_domain(dc.name, **{**dc.params, **v}) for v in variants]

    def domain_variant(self, i: int = 0, **changes):
        """A copy of domain i with changed parameters (e.g. a new regime to test)."""
        dc = self.cfg.domain
        variants = dc.simulators or [{}]
        return create_domain(dc.name, **{**dc.params, **variants[i % len(variants)], **changes})

    @property
    def device(self):
        return _device(self.cfg.training.device)

    def _regimes(self, dom):
        return self.cfg.domain.regimes or (dom.regimes[:1] if dom.regimes else ["base"])

    def generate_data(self):
        """Training data (one per simulator) and validation: from file or from the domain simulator."""
        dc, s = self.cfg.domain, self.cfg.training.seed
        if dc.training_data:
            paths = dc.training_data
            trains = [torch.load(paths[i % len(paths)], weights_only=True) for i in range(len(self.domains))]
        else:
            trains = [concat(*[d.generate(dc.episodes_per_regime, dc.samples_per_episode, r, 1000 * s + i)
                               for i, r in enumerate(self._regimes(d))]) for d in self.domains]
        if dc.validation_data:
            val = torch.load(dc.validation_data, weights_only=True)
        else:
            d0 = self.domains[0]
            val = concat(*[d0.generate(dc.validation_episodes, dc.samples_per_episode, r, 1000 * s + 50 + i)
                           for i, r in enumerate(self._regimes(d0))])
        return trains, val

    def train(self, trains=None, val=None, verbose=True):
        t0 = time.time()
        if trains is None or val is None:
            g_tr, g_val = self.generate_data()
            trains, val = trains or g_tr, val if val is not None else g_val
        if isinstance(trains, dict):
            trains = [trains]
        self.training_data, self.validation = trains, val
        m, c, e = self.cfg.model, self.cfg.colony, self.cfg.training
        # size of what is stored in memory: defined by the domain (memory_values)
        dv = m.d_val or int(self.domains[0].memory_values(subset(trains[0], torch.arange(2))).shape[-1])
        if verbose:
            print(f"[{self.cfg.name}] training {c.n_agents} agents on {self.device} "
                  f"({len(self.domains)} data source(s))", flush=True)
        self.evolution = self.evolution_data()
        self.audit_splits()
        if m.predictor != "eho":
            self.agents = self._train_operators(trains, verbose)
            self.calibrate(val)
            self.history.append({"event": "training", "seconds": round(time.time() - t0, 1)})
            if verbose:
                print(f"[{self.cfg.name}] done in {time.time() - t0:.0f} s", flush=True)
            return self
        self.agents = build_hive(
            self.domains, trains, val, n_agents=c.n_agents, diverse=c.diverse, epochs=e.epochs, d_val=dv,
            seed=e.seed, device=self.device, bootstrap=c.bootstrap, archs=c.architectures or None,
            model_kwargs=dict(hopfield_steps=m.hopfield_steps, j_init=m.j_init, j_max=m.j_max, top_k=m.top_k,
                              memory=m.memory, d=m.d, n_slices=m.n_slices, ecology=m.ecology, core=m.core,
                              mpc_kwargs={"novelty_mode": m.novelty}),
            fit_kwargs=dict(lr=e.lr, episodes_per_batch=e.episodes_per_batch, eco_warmup=e.eco_warmup,
                            succession=m.succession, schedule=e.rate, evo=self.evolution),
            verbose=verbose)
        self.calibrate(val)
        self.history.append({"event": "training", "seconds": round(time.time() - t0, 1)})
        if verbose:
            print(f"[{self.cfg.name}] done in {time.time() - t0:.0f} s", flush=True)
        return self

    def _train_operators(self, trains, verbose=True):
        """Operator ensemble (v0.10.4): each agent with a different seed and a subset of episodes
        (like build_hive), trained with fit_operator. Each agent's data come from its simulator."""
        from .operators import create_operator, fit_operator
        m, c, e = self.cfg.model, self.cfg.colony, self.cfg.training
        agents = []
        for a in range(c.n_agents):
            torch.manual_seed(1000 * e.seed + a)
            i = a % len(self.domains)
            dom, full = self.domains[i], trains[i % len(trains)]
            eps = full["episode"].unique()
            keep = eps[torch.randperm(eps.numel())[: max(1, int(c.bootstrap * eps.numel()))]] if c.bootstrap < 1 else eps
            tr = subset(full, torch.nonzero(torch.isin(full["episode"], keep)).flatten())
            op = create_operator(m.predictor, dom, example=tr, **m.predictor_kwargs).to(self.device)
            oob = None
            if e.epoch_selection == "oob":                # v0.11.1: pick the epoch on the out-of-bag episodes
                if c.bootstrap >= 1:
                    raise ValueError("training.epoch_selection='oob' needs colony.bootstrap < 1 (no out-of-bag episodes)")
                oob = subset(full, torch.nonzero(~torch.isin(full["episode"], keep)).flatten())
            elif e.epoch_selection != "last":
                raise ValueError(f"training.epoch_selection must be 'last' or 'oob', not {e.epoch_selection!r}")
            log = fit_operator(op, tr, epochs=e.epochs, lr=e.lr, episodes_per_batch=e.episodes_per_batch,
                               schedule=e.rate, val=oob)
            op.eval()
            op.hive_info = {"predictor": m.predictor, "simulator": getattr(dom, "simulator", dom.name), **m.predictor_kwargs}
            if "best_epoch" in log:
                op.hive_info["best_epoch"] = log["best_epoch"]
            op.init_kwargs = dict(m.predictor_kwargs)
            op.domain_index = i
            agents.append(op)
            if verbose:
                print(f"  agent {a + 1}/{c.n_agents} done ({m.predictor}, {op.hive_info['simulator']})", flush=True)
        return agents

    def audit_splits(self, calib=None, val=None):
        """Provenance audit (v0.9.5), mandatory when training and when calibrating: no split may
        share episodes or samples with another (training, validation, evolution, calibration).
        It detects, for example, the same file used for training and for calibration."""
        from .domains import assert_disjoint
        # v0.9.7: audits the validation ACTUALLY used (not the previous one) and everything that has influenced
        # the model: initial training PLUS what was incorporated during continual learning
        parts = {"validation": val if val is not None else self.validation,
                  "evolution": getattr(self, "evolution", None), "calibration": calib}
        learning = list(self.training_data or [])
        for per_agent in getattr(self, "_accumulated", None) or []:
            learning.extend(per_agent)
        if not learning and getattr(self, "deployment_only", False) and any(
                d is not None for d in (calib, getattr(self, "evolution", None))):
            # v0.12.3: a deployment file carries no training data, so calibration patients could not be checked
            # against them and the guarantee would rest on trust. Calibrate before saving, or save with mode="resume".
            raise RuntimeError("Cannot audit calibration data against the training data of a model loaded from a "
                               "DEPLOYMENT file: calibrate before saving, or load a file saved with mode='resume'.")
        for i, tr in enumerate(learning):
            for name, ds in parts.items():
                if ds is not None:
                    assert_disjoint(tr, ds, f"training[{i}] and {name}")
        names = [n for n, d in parts.items() if d is not None]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                assert_disjoint(parts[a], parts[b], f"{a} and {b}")

    def evolution_data(self):
        """Episodes for expert selection (extinction and invasion), distinct from the validation
        (v0.9.3). From file, or generated with a different seed. If the data come from file and there is
        no evolution file, returns None: the ecology uses the validation, which then becomes part of the
        model's development and must not be cited as independent evidence."""
        dc, s = self.cfg.domain, self.cfg.training.seed
        if dc.evolution_data:
            return torch.load(dc.evolution_data, weights_only=True)
        if dc.training_data or dc.validation_data:
            return None
        d0 = self.domains[0]
        return concat(*[d0.generate(dc.validation_episodes, dc.samples_per_episode, r, 1000 * s + 60 + i)
                        for i, r in enumerate(self._regimes(d0))])

    def calibration_data(self, round_no: int = 0):
        """Episodes for the LTT guarantee: from file or generated (seeds distinct from validation).
        round_no: when recalibrating after incorporate(), NEW patients are generated (another seed); with a file
        the same set is reused, which weakens independence: provide more patients."""
        dc, s = self.cfg.domain, self.cfg.training.seed
        if dc.calibration_data:
            return torch.load(dc.calibration_data, weights_only=True)
        d0 = self.domains[0]
        regs = self._regimes(d0)
        n = max(1, dc.calibration_episodes // len(regs))
        return concat(*[d0.generate(n, dc.samples_per_episode, r, 1000 * s + 77 + i + 131 * round_no)
                        for i, r in enumerate(regs)])

    def calibrate(self, val, calib=None):
        """Calibrated quorum for predicting and novelty/error scales for deciding what to simulate.

        With colony.calibration = "ltt", the scale and τ come from `val` and the threshold is certified with
        OTHER episodes (`calib`), using one query per episode: this way the observations are
        exchangeable and the Learn-then-Test guarantee is valid per patient, not per sample."""
        c = self.cfg.colony
        self._calibrate_predictor(val, calib)
        # the simulation value uses the EHO's internal memory (embed); with another base predictor it does not exist
        self.value = SimulationValue(self.agents, k=c.k_context, use_error=self.cfg.active.use_error,
                                     decay=self.cfg.active.error_forgetting).fit(val) \
            if all(hasattr(a, "embed") for a in self.agents) else None
        self.validation = val
        return self

    def _calibrate_predictor(self, val, calib=None, round_no: int = 0):
        """Scale, τ and abstention threshold with the CURRENT version of the agents.

        v0.9.6: one certificate PER PROTOCOL. For each number of context measurements in
        colony.protocols (by default, only k_context) a separate predictor is calibrated; when predicting,
        the one matching the received measurements is used. Each LTT certificate holds separately with
        probability 1 - δ (for all to hold at once, divide δ by the number of protocols)."""
        c = self.cfg.colony
        ks = sorted(set(list(c.protocols) + [c.k_context]))
        if c.calibration == "ltt":
            calib = calib if calib is not None else self.calibration_data(round_no)
        self.audit_splits(calib, val)
        self.predictors = {}
        # v0.9.7: with several protocols, δ is split (union bound) so that all hold at once
        delta_k = c.delta / len(ks) if c.joint_guarantee else c.delta
        for k in ks:
            P, Y, CE = predict_with_inspection(self.agents, val, k=k)
            if k == c.k_context:
                self.scale = (P.mean(0) - Y).abs().median(0).values.clamp(min=1e-4) * 2.0
        for k in ks:
            P, Y, CE = predict_with_inspection(self.agents, val, k=k)
            if c.calibration == "ltt":
                Pc, Yc, CEc, epc = predict_with_inspection(self.agents, calib, k=k, return_episodes=True)
                idx = torch.tensor([int(torch.nonzero(epc == e)[0]) for e in epc.unique()])
                pr = ColonyPredictor(self.scale, mode=c.prediction)
                if c.absolute_tolerance is not None:
                    pr.fail_scale = torch.tensor(c.absolute_tolerance, dtype=torch.float32)
                pr = pr.fit(
                    P, Y, CE, method="ltt", risk=c.risk, delta=delta_k, tolerance=1.0 if c.absolute_tolerance is not None else c.tolerance,
                    calib=(Pc[:, idx], Yc[idx], CEc[:, idx]))
            else:
                pr = ColonyPredictor(self.scale, mode=c.prediction).fit(P, Y, CE, target_coverage=c.coverage)
            self.predictors[k] = pr
        self.predictor = self.predictors[c.k_context]
        self.calibration_current = True
        from .sentinel import agents_fingerprint
        self._certificates_issued = getattr(self, "_certificates_issued", 0) + 1
        self.protocol = {
            "k_context": c.k_context, "calibration": c.calibration, "prediction": c.prediction, "protocols": ks,
            "fingerprint": agents_fingerprint(self.agents),             # exact version of the certified model
            "certificate": {                                    # v0.9.7: what the certificate claims
                "context_selection": "k random measurements among the patient's (split_episodes)",
                "statistical_unit": "one query per patient (episode)",
                "error": "mean absolute error of the scalars, scaled by the colony scale",
                "tolerance": c.absolute_tolerance if c.absolute_tolerance is not None else c.tolerance,
                "absolute_tolerance": c.absolute_tolerance is not None,
                "risk": c.risk, "delta_per_protocol": delta_k,
                "joint_delta": c.delta if c.joint_guarantee else min(1.0, c.delta * len(ks)),
                "distribution": {"domain": self.cfg.domain.name, "regimes": list(self._regimes(self.domains[0]))},
                "issued": self._certificates_issued,
                "note": "each recalibration issues a new certificate; the probability that ALL those "
                        "issued in a campaign hold at once is >= 1 - (issues x delta)"}}
        return self

    # ------------------------------------------------------------------ use
    @torch.no_grad()
    def _certify(self, P, CE, k_ctx: int):
        """SINGLE certified decision function (v0.9.7), shared by predict() and evaluate_collective().
        Returns (prediction, accepted, support, info). It is marked as accepted only if, at the same time: a
        certificate exists for this number of measurements, the calibration is current and the agents are
        exactly the ones that were calibrated (SHA-256 fingerprint)."""
        from .sentinel import agents_fingerprint
        prs = getattr(self, "predictors", None) or {}
        pr = prs.get(k_ctx)
        protocol_ok = pr is not None
        pr = pr if pr is not None else self.predictor
        pred, ok, support = pr.predict(P, CE)
        current = getattr(self, "calibration_current", True)
        prot = getattr(self, "protocol", None) or {}
        model_ok = prot.get("fingerprint") is None or prot["fingerprint"] == agents_fingerprint(self.agents)
        if not (current and model_ok and protocol_ok):
            ok = torch.zeros_like(ok)
        return pred, ok, support, {"calibration_current": current, "protocol_matches": protocol_ok,
                                 "model_matches": model_ok, "k_context_used": k_ctx, "predictor": pr}

    @staticmethod
    def _validate_context(query, context, who="predict"):
        """Query and context from the same patient and with no shared samples. Returns the context or None."""
        from .domains.base import sample_hashes
        if context is None or not context["episode"].numel():
            return None
        if context["episode"].unique().numel() > 1:
            raise ValueError(f"{who}: the context mixes several episodes; it must be a single patient")
        if "episode" in query and (query["episode"].unique().numel() > 1
                                      or int(query["episode"][0]) != int(context["episode"][0])):
            raise ValueError(f"{who}: the query and the context must be from the same episode (patient)")
        if sample_hashes(query) & sample_hashes(context):
            raise ValueError(f"{who}: some samples are in both the query and the context")
        return context

    @torch.no_grad()
    def predict(self, query, context=None):
        """Collective prediction. context: labeled measurements from the SAME patient as the query.
        Returns scalars, fields, accepted (bool per sample), support and each agent's predictions.

        The certificate holds for the calibrated protocol: k context measurements from a single patient,
        taken at random among those available, distinct from the queries. The code checks what it
        can check (a single episode, same identifier, no shared samples); that the
        measurements really belong to that patient is the caller's responsibility."""
        from .hive import context_inspection
        context = self._validate_context(query, context, "predict")
        k_ctx = int(context["episode"].numel()) if context is not None else 0
        outs = [a(query, context=context) for a in self.agents]
        P = torch.stack([o["scalars"].cpu() for o in outs])
        F = torch.stack([o["fields"].cpu() for o in outs])
        ce = context_inspection(self.agents, context) if context is not None else torch.zeros(len(self.agents))
        CE = ce.unsqueeze(-1).expand(-1, P.shape[1])
        pred, ok, support, info = self._certify(P, CE, k_ctx)
        # fields are combined with the weights that support the scalar decision; uniform under abstention.
        # Acceptance certifies the scalar, not the field.
        d2 = (((P - pred.unsqueeze(0)) / info["predictor"].scale) ** 2).mean(-1)          # [A, B]
        W = torch.softmax(-0.5 * d2, 0)
        W = torch.where(ok.unsqueeze(0), W, torch.full_like(W, 1.0 / W.shape[0]))
        fields = (W.unsqueeze(-1).unsqueeze(-1) * F).sum(0)
        info.pop("predictor")
        return {"scalars": pred, "fields": fields, "accepted": ok, "support": support,
                "per_agent": P, "fields_spread": F.std(0), "field_weights": W, **info}

    # ------------------------------------------------------------------ Bayesian memory (v0.10)
    def fit_bayesian_memory(self, r: int = 4, steps: int = 400, data=None, verbose: bool = False,
                                  fields: bool | None = None, observation: str = "independent"):
        """Fits the low-rank Bayesian memory (eho/bayes_memory.py) on the frozen agents.
        fields (v0.10.4): None = field memory if the domain has fields; measured fields enter as
        observations and are predicted with their uncertainty. It is tied to the agents' version: if
        they change (incorporate), it must be refitted. Invalidates the Bayesian certificate and sentinel.
        observation (v0.12.2): "independent" (preregistered) or "curve" (the scalars of a context measurement
        with a measured curve are summaries of that curve and are not counted again; BayesianFieldMemory)."""
        from .bayes_memory import fit_bayes_memory, fit_bayes_field_memory
        from .sentinel import agents_fingerprint
        data = data if data is not None else (self.training_data or [None])[0]
        if data is None:
            raise RuntimeError("fit_bayesian_memory needs the training data (deployment model)")
        if fields is None:
            fields = "fields" in data and data["fields"].numel() > 0 and data["fields"].shape[-1] > 0
        if fields:
            self.mem_bayes = fit_bayes_field_memory(self.agents, data, r=r, steps=steps,
                                                      seed=self.cfg.training.seed, observation=observation)
        else:
            self.mem_bayes = fit_bayes_memory(self.agents, data, r=r, steps=steps,
                                               seed=self.cfg.training.seed, verbose=verbose)
        self._bayes_mem_fingerprint = agents_fingerprint(self.agents)
        from .domains.base import episode_hashes, sample_hashes
        # v0.12.2: remember what the memory was fitted on, so that no certificate or sentinel is calibrated on it
        self._bayes_mem_hashes = (episode_hashes(data), sample_hashes(data))
        self.cert_bayes, self.bayes_sentinel = {}, None
        return self.mem_bayes

    def _assert_not_memory_data(self, ds, name: str):
        """v0.12.2: the patients used to fit the Bayesian memory cannot calibrate its certificate or sentinel
        (the guarantee needs calibration patients the memory has not seen)."""
        h = getattr(self, "_bayes_mem_hashes", None)
        if ds is not None and h is None and getattr(self, "mem_bayes", None) is not None:
            import warnings
            warnings.warn("the Bayesian memory has no record of its fitting data (saved before v0.12.2): "
                          f"{name} cannot be checked against it", stacklevel=3)
        if ds is None or h is None:
            return
        from .domains.base import episode_hashes, sample_hashes
        ep, sm = len(episode_hashes(ds) & h[0]), len(sample_hashes(ds) & h[1])
        if ep or sm:
            raise ValueError(f"{name}: {ep} episodes and {sm} samples were used to fit the Bayesian memory")

    def _mb(self):
        from .sentinel import agents_fingerprint
        if getattr(self, "mem_bayes", None) is None:
            raise RuntimeError("call fit_bayesian_memory() first")
        if self._bayes_mem_fingerprint != agents_fingerprint(self.agents):
            raise RuntimeError("the agents changed since the Bayesian memory was fitted; fit it again")
        return self.mem_bayes

    def calibrate_bayes(self, calib=None, reference=None, protocols=None, signal: str = "bayes",
                       use_fields: bool = True, seed: int | None = None, composite: bool = False,
                       alpha_sentinel: float = 0.1, calib_sentinel=None, failure="mean"):
        """LTT certificate for predict_bayes (v0.10.4; eho/bayes_system.py), one per number of
        context measurements. Risk, δ, tolerance and protocols come from the colony section of the
        configuration (the same as the colony certificate). reference: sets the threshold grid
        (by default, the validation); calib: other patients (by default, calibration_data).
        signal: "bayes" (posterior uncertainty) or "bayes+ensemble" (plus agent disagreement).
        composite (v0.10.4): composite rule sentinel + certificate. For each k ≥ 1 a context
        sentinel is calibrated with a THIRD group of patients (calib_sentinel; by default, generated with
        another seed), and the certificate threshold is certified with the composite decision. With k = 0 there is no
        context to monitor and the certificate is the simple one.
        failure (v0.12.2): event certified, "mean" (preregistered), "max" or an output index (BayesCertificate)."""
        from .bayes_system import BayesCertificate, ContextSentinel
        from .domains import assert_disjoint
        mb, c = self._mb(), self.cfg.colony
        reference = reference if reference is not None else self.validation
        if reference is None:
            raise RuntimeError("calibrate_bayes needs a reference (the validation is not in a deployment model)")
        split_file = (composite and calib is None and calib_sentinel is None and bool(self.cfg.domain.calibration_data))
        calib = calib if calib is not None else self.calibration_data()
        if split_file:
            # v0.12.2: with calibration data from a FILE, calibration_data(round_no=...) returns the same patients,
            # so the sentinel and the certificate cannot each get their own group. The file is split once, by a
            # fixed seed and by patient, into two disjoint halves (sentinel / certificate). Pass calib and
            # calib_sentinel explicitly to choose otherwise.
            from .domains.base import subset
            eps = calib["episode"].unique()
            perm = eps[torch.randperm(eps.numel(), generator=torch.Generator().manual_seed(12345))]
            half = perm[: eps.numel() // 2]
            in_half = torch.isin(calib["episode"], half)
            calib_sentinel = subset(calib, torch.nonzero(in_half).flatten())
            calib = subset(calib, torch.nonzero(~in_half).flatten())
        self.audit_splits(calib, reference)
        self._assert_not_memory_data(calib, "certificate calibration")
        self._assert_not_memory_data(reference, "certificate reference")
        ks = sorted(set(protocols if protocols is not None else list(c.protocols) + [c.k_context]))
        delta_k = c.delta / len(ks) if c.joint_guarantee else c.delta
        if c.absolute_tolerance is not None:
            scale, tol = torch.tensor(c.absolute_tolerance, dtype=torch.float32), 1.0
        else:
            scale, tol = self.scale.detach().cpu().float(), c.tolerance
        s = self.cfg.training.seed if seed is None else seed
        sentinels = {}
        if composite:
            calib_sentinel = calib_sentinel if calib_sentinel is not None else self.calibration_data(round_no=1000)
            self.audit_splits(calib_sentinel)
            self._assert_not_memory_data(calib_sentinel, "sentinel calibration")
            assert_disjoint(calib_sentinel, calib, "sentinel and certificate calibration")
            assert_disjoint(calib_sentinel, reference, "sentinel calibration and reference")
            sentinels = {k: ContextSentinel(k, alpha_sentinel, use_fields)
                          .fit(mb, self.agents, calib_sentinel, seed=1000 * s + 500 + k) for k in ks if k >= 1}
        self.cert_bayes = {k: BayesCertificate(k, c.risk, delta_k, tol, scale, signal, use_fields, sentinels.get(k),
                                            failure)
                           .fit(mb, self.agents, reference, calib, seed=1000 * s + k) for k in ks}
        return {k: v.info for k, v in self.cert_bayes.items()}

    def calibrate_bayes_sentinel(self, calib=None, k: int | None = None, alpha: float = 0.05,
                                 use_fields: bool = True, seed: int | None = None, score: str = "scalars"):
        """Sentinel on the Bayesian memory (v0.10.4): per-patient conformal p-value of the
        standardized surprise under the posterior predictive. calib: patients from the known domain.
        score (v0.12.1): "scalars" (default, as before), "fields", "scalars+fields", "latent" or "all"
        (residuals and latent state, Bonferroni); see BayesSentinel. "all" detected hidden shifts better
        in the exploratory runs, at the cost of visible shifts in the PDE domains (RESULTS.md)."""
        from .bayes_system import BayesSentinel
        mb = self._mb()
        calib = calib if calib is not None else self.calibration_data()
        self.audit_splits(calib)
        self._assert_not_memory_data(calib, "Bayesian sentinel calibration")
        k = self.cfg.colony.k_context if k is None else k
        s = self.cfg.training.seed if seed is None else seed
        self.bayes_sentinel = BayesSentinel(k, alpha, use_fields, score).fit(mb, self.agents, calib, seed=s)
        return self.bayes_sentinel

    def monitor_bayes(self, ds, seed: int = 0):
        """State of each patient in ds: compatible, out_of_distribution or insufficient_evidence."""
        cb = getattr(self, "bayes_sentinel", None)
        if cb is None:
            raise RuntimeError("call calibrate_bayes_sentinel() first")
        states, p, eps = cb.states(self._mb(), self.agents, ds, seed)
        return {"states": states, "p_value": p, "episodes": eps}

    @torch.no_grad()
    def predict_bayes(self, query, context=None, use_fields: bool = True):
        """Personalized prediction with explicit uncertainty: mean, SD (per output) and the
        posterior (m, Σ) of the patient's latent state. Without context it returns the base prediction.
        v0.10.4: with field memory it also predicts fields and their SD, and the measured fields of the
        context inform the posterior. If there is a certificate for this number of measurements
        (calibrate_bayes), "accepted" says which queries the guarantee covers; otherwise everything is False."""
        from .bayes_system import features, posterior_de, predictive_from
        mb = self._mb()
        p_cen = None
        context = self._validate_context(query, context, "predict_bayes")   # v0.10.1: like predict()
        k = int(context["episode"].numel()) if context is not None else 0
        cert = (getattr(self, "cert_bayes", None) or {}).get(k)
        signal = cert.signal if cert is not None else "bayes"
        Rq = features(mb, self.agents, query)
        if context is not None:
            Rc = features(mb, self.agents, context)
            everything = torch.arange(k)
            if cert is not None:
                # v0.12.3: the posterior follows the protocol the certificate was CALIBRATED with (fields used or
                # not); before, cert.use_fields was taken even when the calibration data had no fields
                use_fields = cert.needs_fields(mb)
            m, S = posterior_de(mb, Rc, context["scalars"], everything, context.get("fields"), use_fields)
            if cert is not None:
                p_cen = cert.p_sentinel(mb, Rc, context["scalars"], everything, context.get("fields"))
        else:
            m, S = torch.zeros(mb.r), torch.eye(mb.r)                 # prior: the base prediction
        out = predictive_from(mb, Rq, torch.arange(query["episode"].numel()), m, S, signal)
        z_ctx = None
        if context is not None:
            from .bayes_system import context_surprise, inflate_by_context
            z_ctx = context_surprise(mb, Rc, context["scalars"], everything, context.get("fields"), use_fields)
            if "context" in signal:              # the returned SD is also the inflated one
                out["std"] = inflate_by_context(out["std"], z_ctx)
        protocol_ok = True
        if cert is not None and context is not None and cert.needs_fields(mb):
            # v0.12.2: the certificate was calibrated with the measured fields of the context; without them (or
            # with non-finite values) the posterior is a different protocol and the guarantee does not apply
            cf = context.get("fields")
            protocol_ok = cf is not None and cf.numel() > 0 and bool(torch.isfinite(cf).all())
        if cert is not None and cert.info.get("observation", "independent") != getattr(mb, "observation", "independent"):
            protocol_ok = False                     # v0.12.2: calibrated under another observation model
        if cert is not None and context is not None and not bool(torch.isfinite(context["scalars"]).all()):
            protocol_ok = False                     # v0.12.2: a missing context value is not a measurement
        ok = cert.accept(out["std"], self.agents, mb, p_cen, pred=out["scalars"]) if cert is not None and protocol_ok \
            else torch.zeros(out["scalars"].shape[0], dtype=torch.bool)
        return {**out, "m": m, "Sigma": S, "latent_uncertainty": float(torch.trace(S)), "accepted": ok,
                "certificate": cert is not None and bool(cert.info.get("certificate", False)), "k_context_used": k,
                "p_context_sentinel": p_cen, "context_surprise": z_ctx,
                "composite": cert is not None and cert.sentinel is not None, "certificate_protocol_met": protocol_ok}

    @torch.no_grad()
    def design_measurements(self, candidates, target=None, n: int = 2, cost=None, criterion: str = "target",
                           context=None, lam: float = 1.0):
        """What to measure on a patient (v0.10). candidates: possible conditions (unlabeled);
        target: conditions whose prediction is of interest. Chooses n candidates by expected reduction of the
        target uncertainty per unit cost ("target"), by information about the latent state
        ("d_optimal") or at random. It does not need the measured values: in the linear-Gaussian model the
        uncertainty after measuring does not depend on what is measured. Returns indices into `candidates`.
        Uses the scalar part of the memory only: with a field memory the measured curves (and the "curve"
        observation model) are not taken into account, so the design is approximate there (v0.12.3: warned)."""
        from .bayes_memory import base_and_features, choose_measurements
        mb = self._mb()
        if hasattr(mb, "Jf"):
            import warnings
            warnings.warn("design_measurements uses the scalar posterior only; measured fields are ignored",
                          stacklevel=2)
        Jp = mb.J(base_and_features(self.agents, candidates)[1])
        Jt = mb.J(base_and_features(self.agents, target)[1]) if target is not None else None
        S0 = None
        if context is not None and context["episode"].numel():
            mu_c, f_c = base_and_features(self.agents, context)
            S0 = mb.posterior(mb.J(f_c), (context["scalars"].float() - mu_c) / mb.y_scale)[1]
        g = torch.Generator().manual_seed(self.cfg.training.seed)
        idx, S = choose_measurements(mb, Jp, Jt, n=n, cost=cost, lam=lam, criterion=criterion, Sigma=S0, generator=g)
        return {"indices": idx, "latent_uncertainty": float(torch.trace(S)),
                "target_variance": float(torch.einsum("tdr,rs,tds->", Jt, S, Jt)) if Jt is not None else None}

    @torch.no_grad()
    def novelty(self, batch):
        """Novelty value per sample in [0, 1] (≈0 known, ≈1 new), averaged over the colony."""
        return self.value.nov.values(batch).mean(0)

    @torch.no_grad()
    def _reference_risk(self, scale):
        """Ensemble risk (scaled mean absolute error) on the campaign reference: the validation
        plus what was held out in previous rounds. None of this was used to fit the agents."""
        ref = concat(self.validation, *getattr(self, "_reference", [])) if getattr(self, "_reference", None) \
            else self.validation
        ref = {k: v for k, v in ref.items() if k in self.validation}
        P, Y, _ = predict_with_inspection(self.agents, ref, k=self.cfg.colony.k_context)
        return float(((P.mean(0) - Y).abs() / scale).mean())

    def remaining_budget(self):
        """Simulations remaining of the campaign's global cap (None = no cap)."""
        a = self.cfg.active
        rest = []
        if a.total_budget is not None:
            rest.append(a.total_budget - getattr(self, "_simulations_used", 0) - getattr(self, "_reserved", 0))
        if a.run_budget is not None:           # v0.9.5: conditions that still fit in runs
            rest.append((a.run_budget - getattr(self, "_runs", 0)) // max(len(self.domains), 1))
        if a.cost_budget is not None and getattr(self, "_cost", 0.0) >= a.cost_budget:
            rest.append(0)
        return None if not rest else max(min(rest), 0)

    def _rule(self):
        a = self.cfg.active
        if a.stopping == "mvt" and not a.use_error:
            raise ValueError("active.stopping = 'mvt' needs active.use_error = true: the stopping rule measures "
                             "the gain with the inspection error; without it, it would never update")
        if getattr(self, "stopping", None) is None:
            ref = 1.0
            if self.value is not None and self.value.err is not None and self.value.err.q90 is not None:
                ref = max(float(self.value.err.q90.mean()), 1.0)
            self.stopping = StoppingRule(tau=a.tau_campaign, giving_up=a.giving_up, n_min=a.n_min, reference=ref)
        return self.stopping

    def propose(self, candidates, budget=None, seed=0):
        """Chooses, one by one with the colony, the candidate episodes worth simulating.
        It may return fewer than the budget (or none).

        active.stopping = "quorum" (v0.7): the colony chooses and also decides to stop (no quorum, it stops).
        active.stopping = "mvt" (v0.8): the two decisions are separated. The colony only CHOOSES (quorum =
        commitment to a candidate; if it gets stuck, the one with the highest mean value is taken). STOPPING is decided by the
        marginal value rule with a giving-up time (eho/foraging.py). Cross-inhibition grows
        with the budget spent and there is a minimum spontaneous discovery.
        Returns a list of dicts {episode, reason, value, novelty, error}."""
        a = self.cfg.active
        if self.value is None:
            if self.cfg.model.predictor != "eho":
                raise RuntimeError(f"propose() needs the EHO's internal memory; the base predictor is "
                                   f"'{self.cfg.model.predictor}'")
            raise RuntimeError("This is a deployment model (inference only): it cannot propose simulations. "
                               "Use a file saved with mode='resume'.")
        if budget is None:
            budget = a.budget
        if budget < 0:
            raise ValueError("negative budget")
        mvt = a.stopping == "mvt"
        remaining = self.remaining_budget()     # v0.9.4: the global cap applies in ALL modes
        if remaining is not None:
            budget = min(budget, remaining)
        if budget == 0:
            return []
        if mvt and not self._rule().resume():
            return []
        V, eps, parts = self.value.episode_values(candidates)
        used = getattr(self, "_simulations_used", 0)
        chosen, pending = [], list(range(V.shape[1]))
        for t in range(budget):
            if not pending:
                break
            sigma = urgency_sigma(used + t, a.total_budget or 24) if mvt else 4.0
            col = BeeColony(quorum=self.cfg.colony.quorum, sigma=sigma, t_max=60.0, noise=0.05,
                            min_value=a.min_value, seed=1000 * seed + t,
                            gamma_min=a.gamma_min if mvt else 0.0)
            c, _ = colony_select(V[:, pending], col, normalize=False)
            reason = "colony"
            if c is None:
                if not mvt:
                    break
                c, reason = int(V[:, pending].mean(0).argmax()), "forced_compromise"
            j = pending.pop(c)
            chosen.append({"episode": int(eps[j]), "reason": reason, "value": float(V[:, j].mean()),
                             **{k: float(v[:, j].mean()) for k, v in parts.items()}})
        # scouts (v0.6): if the colony chose nothing, inspect a neighborhood not yet seen
        if not chosen and a.scouts > 0 and "inspected" in parts:
            unseen = [j for j in pending if float(parts["inspected"][:, j].mean()) < a.inspection_threshold]
            unseen.sort(key=lambda j: -float(V[:, j].mean()))
            for j in unseen[: min(a.scouts, budget)]:
                chosen.append({"episode": int(eps[j]), "reason": "scout", "value": float(V[:, j].mean()),
                                 **{k: float(v[:, j].mean()) for k, v in parts.items()}})
        return chosen

    def reserve(self, conditions: int, cost: float | None = None):
        """Reserves budget BEFORE launching simulations (v0.9.7). incorporate() can only reject
        results when the GPU hours have already been spent; to really control the budget, the
        flow is: propose -> reserve -> run the simulators -> incorporate (which consumes the reservation and
        records the actual cost). Fails if the reservation does not fit in what remains."""
        import math
        a = self.cfg.active
        if conditions <= 0:
            raise ValueError("reserve: invalid number of conditions")
        if cost is not None and (not math.isfinite(cost) or cost < 0):
            raise ValueError("reserve: invalid cost")
        remaining = self.remaining_budget()
        if remaining is not None and conditions > remaining:
            raise ValueError(f"reserve: {conditions} conditions do not fit in the remaining budget ({remaining})")
        if a.cost_budget is not None:
            if cost is None:
                raise ValueError("reserve: with a cost budget the estimated cost must be given")
            free = a.cost_budget - getattr(self, "_cost", 0.0) - getattr(self, "_reserved_cost", 0.0)
            if cost > free + 1e-12:
                raise ValueError(f"reserve: the estimated cost ({cost}) exceeds what is available ({free})")
        self._reserved = getattr(self, "_reserved", 0) + int(conditions)
        self._reserved_cost = getattr(self, "_reserved_cost", 0.0) + (float(cost) if cost is not None else 0.0)
        return {"reserved_conditions": self._reserved, "reserved_cost": self._reserved_cost}

    def release(self):
        """Cancels pending reservations (simulations that will not be run)."""
        self._reserved, self._reserved_cost = 0, 0.0

    def incorporate(self, new_data, verbose=False, cost: float | None = None, manifest: dict | None = None,
                   ids: list | None = None):
        """TRANSACTIONAL incorporation (v0.9.5): if something fails midway through fitting, the full previous
        state is restored (agents, memories, stopping rule, counters, calibration).
        cost: actual cost of these simulations (e.g. GPU hours), for the cost_budget cap."""
        import copy
        fields = ("agents", "value", "stopping", "predictor", "predictors", "registry", "scale", "_accumulated", "history",
                  "_reserved", "_reserved_cost", "_certificates_issued", "_reference",
                  "_simulations_used", "_runs", "_cost", "calibration_current", "protocol")
        previous = copy.deepcopy({k: getattr(self, k) for k in fields if hasattr(self, k)})
        try:
            return self._incorporate(new_data, verbose, cost, manifest, ids)
        except BaseException:
            for k in fields:
                if k in previous:
                    setattr(self, k, previous[k])
                elif hasattr(self, k):
                    delattr(self, k)
            raise

    def _incorporate(self, new_data, verbose=False, cost=None, manifest=None, run_ids=None):
        import math
        # v0.9.7: the cost must be finite and non-negative, and mandatory if there is a cost budget
        if cost is None:
            if self.cfg.active.cost_budget is not None:
                raise ValueError("incorporate: with a cost budget, the cost of the simulations is mandatory")
        elif not math.isfinite(float(cost)) or float(cost) < 0:
            raise ValueError("incorporate: invalid cost (must be finite and non-negative)")
        """Learns new cases already simulated/measured.
        new_data: one dataset (all agents) or a list with one per agent (each agent
        with the data of ITS simulator). First records how wrong each agent was on them
        (inspection, before learning), then retrains with anchor + replay, and consolidates the memory."""
        a = self.cfg.active
        if self.cfg.model.predictor != "eho":
            raise RuntimeError(f"incorporate() does not yet support the base predictor '{self.cfg.model.predictor}' (only 'eho')")
        if getattr(self, "deployment_only", False):
            raise RuntimeError("This model was loaded from a DEPLOYMENT file (without replay data or what was "
                               "incorporated before). To keep learning, save with mode='resume'.")
        distinct = isinstance(new_data, (list, tuple))
        items = new_data if distinct else [new_data] * len(self.agents)
        if len(items) != len(self.agents):                       # v0.9.5: zip() no longer truncates silently
            raise ValueError(f"incorporate: expected one dataset per agent ({len(self.agents)}), got {len(items)}")
        ids0 = items[0]["episode"].unique()
        for j, d in enumerate(items[1:], 1):
            if not torch.equal(d["episode"].unique(), ids0):
                raise ValueError(f"incorporate: dataset {j} does not have the same conditions (episodes) as dataset 0")
            if d["cond"].shape != items[0]["cond"].shape or not torch.allclose(d["cond"], items[0]["cond"], atol=1e-6):
                raise ValueError(f"incorporate: dataset {j} does not correspond to the same physical conditions as dataset 0")
        n_cond = int(ids0.numel())
        # v0.9.6: each simulation has an identifier (fingerprint of its inputs, order-invariant).
        # Incorporating the same one twice is rejected: it would count double in the budget and in replay.
        import time as _time
        from .domains.base import subset as _sub, episode_hashes
        t_ini = _time.perf_counter()
        fingerprints = [next(iter(episode_hashes(_sub(items[0], torch.nonzero(items[0]["episode"] == e).flatten())))) for e in ids0]
        # v0.9.7: a simulation's identity is its RUN identifier (simulator version,
        # seed, parameters, numerical configuration), given by whoever runs it with ids=[...]. The data
        # fingerprint remains as an additional check: the same simulation on another mesh has another fingerprint.
        if run_ids is not None:
            if len(run_ids) != n_cond or len(set(map(str, run_ids))) != n_cond:
                raise ValueError("incorporate: ids must have a distinct identifier per condition")
            ids = [str(x) for x in run_ids]
        else:
            ids = fingerprints
        if not hasattr(self, "registry"):
            self.registry = []
        seen = {r["id"] for r in self.registry} | {r.get("fingerprint") for r in self.registry}
        repeated = [x for x in ids if x in seen] + [x for x in fingerprints if x in seen] + \
            [x for x in set(ids) if ids.count(x) > 1]
        if repeated and not a.allow_repeated:
            raise ValueError(f"incorporate: {len(repeated)} simulations already incorporated or duplicated (id {repeated[0][:10]}…)")
        remaining = self.remaining_budget()
        if remaining is not None:
            remaining += min(getattr(self, "_reserved", 0), n_cond)      # what was reserved for these simulations
        if remaining is not None and n_cond > remaining:
            if a.strict_budget:
                raise ValueError(f"incorporate: {n_cond} simulations exceed the remaining budget ({remaining})")
        # the calibration stops being valid BEFORE touching the models: if fitting is interrupted, the
        # state stays marked as not calibrated
        self.calibration_current = False
        torch.manual_seed(1000 * self.cfg.training.seed + 7919 * (len(self.history) + 1))
        # v0.10, MEASURED gain: part of the batch is held out as campaign reference (it is not learned
        # from) and the risk on the accumulated reference is measured before and after learning
        measured = a.gain == "measured"
        held_out, risk_before = None, None
        if measured:
            n_ref = int(round(a.reference_fraction * n_cond)) if n_cond >= 2 else 0
            n_ref = min(max(n_ref, 1 if n_cond >= 2 else 0), n_cond - 1)
            if n_ref > 0:
                # v0.10.1: the held-out cases are chosen AT RANDOM. Before, they were those with the highest identifier, and
                # in an ordered pool (known first, new afterwards) that always held out new
                # cases and took them away from learning.
                gen = torch.Generator().manual_seed(1000 * self.cfg.training.seed + 104729 * (len(self.history) + 1))
                ids_ref = ids0[torch.randperm(n_cond, generator=gen)[:n_ref]]
                held_out = {k: v[torch.isin(items[0]["episode"], ids_ref)] for k, v in items[0].items()}
                items = [{k: v[~torch.isin(d["episode"], ids_ref)] for k, v in d.items()} for d in items]
                # and they enter the reference BEFORE measuring: the "before" and "after" risks are evaluated on
                # the same cases, including those of this round (which are not learned from). Before, they entered
                # at the end, so in the first round the reference was only the validation (known
                # regimes) and the gain from learning a new regime was not visible.
                self._reference = getattr(self, "_reference", []) + [held_out]
            scale_ref = self.scale.clone()
            risk_before = self._reference_risk(scale_ref)
        if self.value is not None and self.value.err is not None:
            S = self.value.register(list(items))                     # [A, B] normalized error, before learning
            if S is not None and not measured:
                ep = items[0]["episode"]
                s_ep = [float(S[:, ep == e].mean()) for e in ep.unique()]
                self._rule().register(s_ep)
        self._simulations_used = getattr(self, "_simulations_used", 0) + n_cond
        # actual cost (v0.9.4): one physical condition may involve one run per distinct simulator
        n_sim = len(self.domains) if distinct else 1
        a_ex = a.run_budget
        if a_ex is not None and a.strict_budget and getattr(self, "_runs", 0) + n_cond * n_sim > a_ex:
            raise ValueError("incorporate: the run budget is exceeded")
        self._runs = getattr(self, "_runs", 0) + n_cond * n_sim
        self._cost = getattr(self, "_cost", 0.0) + (float(cost) if cost is not None else 0.0)
        if a.cost_budget is not None and a.strict_budget and self._cost > a.cost_budget:
            raise ValueError("incorporate: the cost budget is exceeded")
        if not hasattr(self, "_accumulated"):
            self._accumulated = [[] for _ in self.agents]
        for i, (m, nd) in enumerate(zip(self.agents, items, strict=True)):
            self._accumulated[i].append(nd)
            everything = concat(*self._accumulated[i])
            data = everything
            if self.training_data is not None and a.replay > 0:
                tr = self.training_data[i % len(self.training_data)]
                eps = tr["episode"].unique()
                g = torch.Generator().manual_seed(self.cfg.training.seed + i + 17 * len(self.history))
                rep = eps[torch.randperm(eps.numel(), generator=g)[: a.replay]]
                data = concat(subset(tr, torch.nonzero(torch.isin(tr["episode"], rep)).flatten()), everything)
            # the memory is rebuilt with EVERYTHING the agent knows (training + incorporated)
            full = everything
            if self.training_data is not None:
                full = concat(self.training_data[i % len(self.training_data)], everything)
            fit_central(m, data, self.validation, epochs=a.finetune_epochs, lr=a.lr_finetune, eco_warmup=1000,
                        anchor_lambda=a.anchor, memory_from=full, evo=getattr(self, "evolution", None),
                        ecology_update=a.ecology_in_finetune)
            m.consolidate(nd)                                  # long-term neural memory
            m.eval()
        if self.value is not None:
            self.value.refit_novelty(self.validation)
        gain = None
        if measured:
            risk_after = self._reference_risk(scale_ref)
            gain = risk_before - risk_after
            self._rule().register_measured(gain, n_cond, risk_before)
        simulators = [getattr(d, "simulator", d.name) for d in self.domains] if distinct else \
            [getattr(self.domains[0], "simulator", self.domains[0].name)]
        for x, hx in zip(ids, fingerprints):                              # provenance manifest
            # user metadata go SEPARATELY: they cannot overwrite id, round, cost or simulators
            self.registry.append({"id": x, "fingerprint": hx, "round_no": len(self.history), "simulators": simulators,
                                  "cost": None if cost is None else float(cost) / n_cond,
                                  "metadata": dict(manifest or {})})
        self._reserved = max(getattr(self, "_reserved", 0) - n_cond, 0)    # the reservation is consumed
        if self._reserved == 0:
            self._reserved_cost = 0.0
        self.history.append({"event": "incorporate", "episodes": n_cond, "conditions": n_cond,
                               "runs": n_cond * n_sim, "cost": cost,
                               "reference_risk_before": risk_before, "measured_gain": gain,
                               "finetune_seconds": round(_time.perf_counter() - t_ini, 2)})
        if a.recalibrate and self.predictor is not None:
            self._calibrate_predictor(self.validation, round_no=len(self.history))
        return self

    @torch.no_grad()
    def evaluate_collective(self, ds, k=None):
        """Error of the REAL predictor (v0.9.4). `evaluate` averages the agents' errors, which is not
        the error of the joint prediction. Returns, for the scalars:
            MAE_agents        mean of the individual errors
            MAE_ensemble      error of the mean of the predictions
            MAE_colony        error of the collective decision (according to colony.prediction)
            MAE_accepted      error of the colony on what it accepts
            coverage          accepted fraction
            selective_risk    fraction of accepted with scaled error > tolerance"""
        c = self.cfg.colony
        k = c.k_context if k is None else k
        if k not in (getattr(self, "predictors", None) or {}):
            raise ValueError(f"evaluate_collective: no calibration for k = {k}; "
                             f"available protocols: {sorted(getattr(self, 'predictors', {}) or {})}")
        P, Y, CE = predict_with_inspection(self.agents, ds, k=k)
        pred, ok, _, info = self._certify(P, CE, k)                 # same path as predict()
        err = (pred - Y).abs().mean(-1)
        fs = getattr(info["predictor"], "fail_scale", None)
        e_n = ((pred - Y).abs() / fs).mean(-1) if fs is not None else ((pred - Y).abs() / info["predictor"].scale).mean(-1)
        fails = (e_n > (1.0 if fs is not None else c.tolerance)) | ~torch.isfinite(e_n)   # v0.12.2: NaN = failure
        return {"MAE_agents": float((P - Y).abs().mean()), "MAE_ensemble": float((P.mean(0) - Y).abs().mean()),
                "MAE_colony": float(err.mean()),
                "MAE_accepted": float(err[ok].mean()) if ok.any() else float("nan"),
                "coverage": float(ok.float().mean()),
                "selective_risk": float(fails[ok].float().mean()) if ok.any() else float("nan")}

    def evaluate(self, ds, k=None):
        """Mean of the agents' INDIVIDUAL errors (not that of the collective predictor:
        for that, `evaluate_collective`)."""
        k = self.cfg.colony.k_context if k is None else k
        res = [evaluate_fewshot(m, ds, k) for m in self.agents]
        return {key: sum(r[key] for r in res) / len(res) for key in res[0]}

    def summary(self):
        return {"name": self.cfg.name, "version": VERSION, "domain": self.cfg.domain.name,
                "agents": [getattr(m, "hive_info", {}) for m in self.agents],
                "parameters_per_agent": [sum(p.numel() for p in m.parameters()) for m in self.agents],
                "history": self.history}

    # ------------------------------------------------------------------ persistence
    def save(self, path, include_data: bool = False, mode: str | None = None, format: str | None = None):
        """Saves the full colony (weights + memories + calibration + state of the active campaign).
        include_data=False by default: the training data are NOT saved inside the model.

        PRIVACY WARNING (v0.9.3): include_data=False is NOT a guarantee of clinical privacy. The
        file keeps the validation set and memories (nodes, values) derived from the training
        data. Do not distribute a .eho trained on patient data outside the authorized environment.
        SECURITY WARNING: the format is pickle (torch.save). Only load files from a trusted source."""
        # v0.9.4: two formats. "resume": checkpoint to continue learning in an
        # equivalent way (training data, what was incorporated, evolution, campaign). "deployment": inference
        # only; when it is loaded, incorporate() refuses to continue (the replay would be different).
        mode = mode or ("resume" if include_data else "deployment")
        if mode not in ("resume", "deployment"):
            raise ValueError("mode must be 'resume' or 'deployment'")
        include_data = mode == "resume"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # v0.9.6: deployment uses the SAFE format by default (only tensors and JSON, no pickle)
        format = format or ("safe" if mode == "deployment" else "pickle")
        if format == "safe":
            if mode != "deployment":
                raise ValueError("the safe format only exists for mode='deployment'")
            from .persistence import export_state
            return export_state(self, path, VERSION)
        state = {"version": VERSION, "config": self.cfg.a_dict(),
                  "agents": [m.to("cpu") for m in self.agents], "predictor": self.predictor,
                  "value": self.value, "scale": self.scale,
                  # v0.9.5: the deployment file no longer carries the validation set
                  "validation": self.validation if include_data else None,
                  "protocol": getattr(self, "protocol", None), "cost": getattr(self, "_cost", 0.0),
                  "predictors": getattr(self, "predictors", None), "registry": getattr(self, "registry", []),
                  "mem_bayes": getattr(self, "mem_bayes", None), "bayes_mem_fingerprint": getattr(self, "_bayes_mem_fingerprint", None),
                  "bayes_mem_hashes": [sorted(x) for x in self._bayes_mem_hashes] if getattr(self, "_bayes_mem_hashes", None) else None,
                  "cert_bayes": getattr(self, "cert_bayes", None), "bayes_sentinel": getattr(self, "bayes_sentinel", None),
                  "campaign_reference": getattr(self, "_reference", None) if include_data else None,
                  "history": self.history,
                  "stopping": getattr(self, "stopping", None),
                  "simulations_used": getattr(self, "_simulations_used", 0),
                  "calibration_current": getattr(self, "calibration_current", True),
                  "mode": mode, "runs": getattr(self, "_runs", 0),
                  "accumulated": getattr(self, "_accumulated", None) if include_data else None,
                  "evolution": getattr(self, "evolution", None) if include_data else None,
                  "training_data": self.training_data if include_data else None}
        torch.save(state, path)
        for m in self.agents:
            m.to(self.device)
        return path

    @classmethod
    def load(cls, path, device: str | None = None, allow_pickle: bool = False) -> "Twin":
        """Loads a colony. SECURITY: it deserializes Python objects (pickle); a malicious file can
        execute code. Only load .eho files created by you or from a trusted source."""
        import pickle
        try:                                   # v0.9.6: first without executing code
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError):
            state = None
        from ._compat import is_safe_format
        if is_safe_format(state):                                   # also files written up to v0.10.4
            from .persistence import import_state
            return import_state(cls, state, device)
        if not allow_pickle:
            raise RuntimeError("The file is not in the safe format. Only if you created it yourself, load it "
                               "with Twin.load(path, allow_pickle=True).")
        from ._compat import pickle_module, translate_objects
        # v0.11: checkpoints written with the Spanish names load too (modules, classes, attributes, keys)
        state = translate_objects(torch.load(path, map_location="cpu", weights_only=False, pickle_module=pickle_module))
        cfg = Config.from_dict(state["config"])
        if device:
            cfg.training.device = device
        g = cls(cfg, agents=state["agents"])
        for m in g.agents:
            m.to(g.device).eval()
        g.predictor, g.value, g.scale = state["predictor"], state["value"], state["scale"]
        g.validation, g.history = state["validation"], state["history"]
        g.training_data = state.get("training_data")
        g.stopping = state.get("stopping")
        g._simulations_used = state.get("simulations_used", 0)
        g.calibration_current = state.get("calibration_current", True)
        g._runs = state.get("runs", 0)
        g._cost = state.get("cost", 0.0)
        g.registry = state.get("registry", [])
        if state.get("mem_bayes") is not None:
            g.mem_bayes, g._bayes_mem_fingerprint = state["mem_bayes"], state["bayes_mem_fingerprint"]
            h = state.get("bayes_mem_hashes")
            g._bayes_mem_hashes = (set(h[0]), set(h[1])) if h else None
            g.cert_bayes, g.bayes_sentinel = state.get("cert_bayes") or {}, state.get("bayes_sentinel")
            from .bayes_system import rebind_legacy_fingerprints    # checkpoints written up to v0.10.4
            rebind_legacy_fingerprints(g.agents, g.mem_bayes, g.cert_bayes.values(), g.bayes_sentinel)
        if state.get("campaign_reference"):
            g._reference = state["campaign_reference"]
        if state.get("predictors"):
            g.predictors = state["predictors"]
        if state.get("protocol") is not None:
            g.protocol = state["protocol"]
        g.evolution = state.get("evolution")
        if state.get("accumulated") is not None:
            g._accumulated = state["accumulated"]
        g.deployment_only = state.get("mode", "deployment") == "deployment" and g.training_data is None
        if g.value is not None:                                   # shares the loaded agents
            g.value.nov.agents = g.agents
            if g.value.err is not None:
                g.value.err.agents = g.agents
        return g
