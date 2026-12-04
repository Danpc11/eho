"""Central AI module: the general-purpose EHO.

It connects to any domain (eho/domains) and to the other two modules:
    memory (eho/memory)   in-context episodic + long-term neural + plasmodial
    colony (eho/colony)   collective decisions among several central models

tokens -> encoder -> slicing -> Hopfield core (energy) -> global state
       -> + memory (read) -> ecosystem of experts -> fields and scalars
"""
import torch
import torch.nn as nn

from .slicing import PhysicsSlicing
from .hopfield import EnergyHopfieldCore, AttentionCore, IdentityCore
from .ecology import EcoMoE, Expert, GenericExpert
from .memory import MemorySystem, NoveltyMap
from . import to_device
from ._compat import SpanishAliases


class EHOCentral(SpanishAliases, nn.Module):
    def __init__(self, domain, d: int = 48, n_slices: int = 12, hopfield_steps: int = 3, j_init: int = 4,
                 j_max: int = 12, top_k: int = 2, memory: str = "full", d_val: int | None = None,
                 mpc_kwargs=None, ltm_kwargs=None, ecology: bool = True, core: str = "hopfield"):
        """memory: "none" | "episodic" | "full" (episodic + neural + plasmodial).
        core (v0.10.2): "hopfield" | "attention" (conventional transformer) | "shared_attention"
        (the same block at every step) | "none". The last three are ablations of the core."""
        super().__init__()
        self.domain = domain
        dc, nf, ns = domain.d_cond, domain.n_fields, domain.n_scalars
        self.encoder = nn.Sequential(nn.Linear(domain.d_point + dc, d), nn.GELU(), nn.Linear(d, d))
        self.slicing = PhysicsSlicing(d, n_slices)
        self.core_kind = core
        if core == "hopfield":
            self.core = EnergyHopfieldCore(d, n_heads=4, d_head=12, n_patterns=32, steps=hopfield_steps, alpha=0.1)
        elif core in ("attention", "shared_attention"):
            self.core = AttentionCore(d, n_heads=4, steps=hopfield_steps, shared=(core == "shared_attention"))
        elif core == "none":
            self.core = IdentityCore(d)
        else:
            raise ValueError(f"unknown core: {core!r} (hopfield | attention | shared_attention | none)")
        self.pool = nn.Sequential(nn.Linear(d + dc, d), nn.GELU(), nn.Linear(d, d))
        if domain.expert == "blood":
            factory = lambda: Expert(d, dc, nf)
        else:
            factory = lambda: GenericExpert(d, dc, nf, ns)
        self.moe = EcoMoE(d, dc, n_fields=nf, j_init=j_init, j_max=j_max, top_k=top_k, expert_factory=factory)
        self.use_ecology = ecology
        self.memory_mode = memory
        if memory == "none":
            self.memory = None
        else:
            full = memory == "full"
            dv = d_val or domain.n_scalars
            self.memory = MemorySystem(d, dv, use_episodic=True, use_ltm=full, use_mpc=full,
                                       mpc_kwargs=mpc_kwargs, ltm_kwargs=ltm_kwargs)
        # novelty map: every agent stores "where it has been". It uses the memory's key space
        # (projected and normalized) if it exists: it separates the new much better than the raw state.
        self.novelty_map = NoveltyMap(self.memory.key_proj[0].out_features if self.memory is not None else d,
                                      thresh=0.01)

    @property
    def device(self):
        return next(self.parameters()).device

    def embed(self, batch, return_energy=False):
        pts, cond = batch["points"], batch["cond"]
        B, N, _ = pts.shape
        h = self.encoder(torch.cat([pts, cond.unsqueeze(1).expand(B, N, -1)], -1))
        z, w = self.slicing(h)
        out = self.core(z, return_energy=return_energy)
        zT, energies = out if return_energy else (out, None)
        h_hat = self.slicing.deslice(zT, w) + h
        pooled = self.pool(torch.cat([self.core.norm(zT).mean(1), cond], -1))
        return h_hat, pooled, energies

    def forward(self, batch, dense=False, return_energy=False, episodic_self=False, context=None):
        """episodic_self: in training, each sample reads from the OTHER samples of its episode.
        context: labeled batch from the same episode for adaptation in use (no gradient)."""
        batch = to_device(batch, self.device)
        h_hat, pooled, energies = self.embed(batch, return_energy)
        pooled0 = pooled
        if self.memory is not None:
            if episodic_self:
                ep = batch["episode"]
                mask = (ep.unsqueeze(1) == ep.unsqueeze(0)) & ~torch.eye(ep.numel(), dtype=torch.bool, device=ep.device)
                if self.training:
                    # variable context size (including 0) so the model works with k = 0, 1, 2, ...
                    keep_p = torch.rand(ep.numel(), 1, device=ep.device)
                    keep_p = torch.where(torch.rand_like(keep_p) < 0.2, torch.zeros_like(keep_p), keep_p)
                    mask = mask & (torch.rand(mask.shape, device=ep.device) < keep_p)
                m = self.memory.read(pooled, pooled, self.domain.memory_values(batch), mask)
            elif context is not None:
                context = to_device(context, self.device)
                _, cp, _ = self.embed(context)
                m = self.memory.read(pooled, cp, self.domain.memory_values(context), None)
            else:
                m = self.memory.read(pooled)
            pooled = pooled + m
        extra = batch.get(self.domain.extra_key) if self.domain.extra_key else None
        fields, scal, pi, per_expert = self.moe(h_hat, pooled, batch["cond"], extra, dense=dense)
        scal = self.domain.postprocess(scal)
        return {"fields": fields, "scalars": scal, "pi": pi, "pooled": pooled0,
                "per_expert": per_expert, "energies": energies}

    @torch.no_grad()
    def energy_trace(self, batch):
        """Energy of the Hopfield core at each DISCRETE step for a batch (v0.9.6).
        The decreasing-energy proof holds in continuous time; with a finite step α there is no bound. This
        measures what actually happens: it returns the energies [steps + 1, B] and the fraction of steps in
        which the energy rises (violations). Use it to report the distribution, not just test cases."""
        if getattr(self, "core_kind", "hopfield") != "hopfield":
            raise ValueError("energy_trace: only the Hopfield core has an energy")
        batch = to_device(batch, self.device)
        x = torch.cat([batch["points"], batch["cond"].unsqueeze(1).expand(-1, batch["points"].shape[1], -1)], -1)
        z = self.slicing(self.encoder(x))[0] if isinstance(self.slicing(self.encoder(x)), tuple) else self.slicing(self.encoder(x))
        with torch.enable_grad():
            _, energies = self.core(z, return_energy=True)
        if torch.is_tensor(energies):                 # the core returns [B, steps + 1]
            E = energies.reshape(energies.shape[0], -1).T
        else:
            E = torch.stack([e.reshape(-1) for e in energies])
        rises = (E[1:] - E[:-1]) > 1e-6 * E.abs().clamp(min=1.0)[:-1]
        return {"energies": E, "violation_fraction": float(rises.float().mean()),
                "max_increase": float((E[1:] - E[:-1]).max())}

    @torch.no_grad()
    def compact(self):
        """Removes extinct experts from the model (v0.9). The ecology leaves 2 of 6 species, but all
        6 experts were still stored: they are 92 % of the parameters. Predictions do not change (the
        extinct ones have zero weight in the router). After compacting no invasions are possible:
        use it to save or deploy, not midway through a training run with invasion."""
        moe = self.moe
        keep = torch.nonzero(moe.active).flatten()
        j = moe.active.numel()
        if keep.numel() == j:
            return 0
        before = sum(p.numel() for p in self.parameters())
        moe.experts = torch.nn.ModuleList([moe.experts[i] for i in keep.tolist()])
        moe.keys = torch.nn.Parameter(moe.keys.data[keep].clone())
        for name, buf in list(moe.named_buffers(recurse=False)):
            if buf.dim() >= 1 and buf.shape[0] == j:
                setattr(moe, name, buf[keep].clone())
        for attr in ("j_max", "n_experts"):
            if hasattr(moe, attr):
                setattr(moe, attr, int(keep.numel()))
        return before - sum(p.numel() for p in self.parameters())

    def _map_key(self, pooled):
        return self.memory.key_proj(pooled) if self.memory is not None else pooled

    @torch.no_grad()
    def map_visit(self, batch):
        """Records the visited states in the novelty map (does not require labels)."""
        batch = to_device(batch, self.device)
        _, pooled, _ = self.embed(batch)
        return self.novelty_map.write(self._map_key(pooled))

    @torch.no_grad()
    def map_novelty(self, batch):
        batch = to_device(batch, self.device)
        _, pooled, _ = self.embed(batch)
        return self.novelty_map.novelty(self._map_key(pooled))

    @torch.no_grad()
    def consolidate(self, batch, pooled=None):
        """Writes labeled examples into the long-term memories (neural and plasmodial)
        and records the states in the novelty map.
        pooled (v0.9): global state already computed in the forward pass of the same batch; avoids going
        through the Hopfield core again (one third of the passes through the core in training)."""
        batch = to_device(batch, self.device)
        if pooled is None:
            _, pooled, _ = self.embed(batch)
        self.novelty_map.write(self._map_key(pooled))
        if self.memory is None:
            return {}
        vals = self.domain.memory_values(batch)
        desc = self.memory.episode_descriptor(pooled, vals, batch["episode"]) if "episode" in batch else None
        return self.memory.write(pooled, vals, epi_desc=desc)

    @torch.no_grad()
    def novelty(self, batch, mode=None):
        """mode: "cosine" | "resistance" | None (the one configured in the plasmodial memory)."""
        batch = to_device(batch, self.device)
        _, pooled, _ = self.embed(batch)
        if self.memory is None:
            return torch.ones(pooled.shape[0], device=pooled.device)
        return self.memory.novelty(pooled, mode)

    @torch.no_grad()
    def representations(self, batch):
        """Representations to compare novelty detectors in the same space:
        pooled (global state), key (plasmodial memory key) and map (novelty map key)."""
        batch = to_device(batch, self.device)
        h_hat, pooled, _ = self.embed(batch)
        out = {"pooled": pooled, "map": self._map_key(pooled), "tokens": h_hat}      # tokens: v0.10.3
        if self.memory is not None:
            out["key"] = self.memory.novelty_key(pooled)
        return out
