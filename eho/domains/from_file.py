"""File-backed domain (v0.7): a set of ALREADY run simulations as a reserve pool.

It serves for everything that is not generated on the fly: the reserve of 300-600 blood DPD simulations, The Well
converted with scripts/convert_the_well.py, or measurements. Each regime is a .pt file with the format
of eho/domains/base.py (dictionary of tensors with "episode"). `generate` takes COMPLETE episodes from the
file, without replacement within a call, so active learning "simulates" by revealing episodes
from the reserve, which is exactly the protocol of the paper.

    domain:
      name: from_file
      params: {files: {healthy: data/dpd_healthy.pt, t2d: data/dpd_t2d.pt}}
      regimes: [healthy]

The dimensions (d_point, d_cond, n_fields, n_scalars) are read from the first file. If the file contains
a "meta" key (dict) with "expert", "extra_key" or "memory_keys", they are respected.
"""
import torch

from .base import Domain, register_domain, subset


@register_domain("from_file")
class DomainFile(Domain):
    name = "from_file"

    def __init__(self, files: dict, excluded_episodes: dict | None = None):
        """excluded_episodes: {regime: [ids]} that this instance never returns (e.g. the test ones)."""
        self.files = dict(files)
        self.regimes = list(self.files)
        self.excluded = {k: set(v) for k, v in (excluded_episodes or {}).items()}
        self._cache = {}
        ds = self._load(self.regimes[0])
        self.d_point = ds["points"].shape[-1]
        self.d_cond = ds["cond"].shape[-1]
        self.n_fields = ds["fields"].shape[-1] if ds["fields"].dim() == 3 else 0
        self.n_scalars = ds["scalars"].shape[-1]
        meta = getattr(self, "_meta", {}) or {}
        self.expert = meta.get("expert", "generic")
        self.extra_key = meta.get("extra_key")
        self.memory_keys = meta.get("memory_keys")

    def _load(self, regime):
        if regime not in self._cache:
            d = torch.load(self.files[regime], weights_only=True)
            self._meta = d.pop("meta", None) if isinstance(d.get("meta"), dict) else None
            self._cache[regime] = d
        return self._cache[regime]

    def episodes(self, regime):
        eps = self._load(regime)["episode"].unique()
        ex = self.excluded.get(regime, set())
        return eps[~torch.isin(eps, torch.tensor(sorted(ex), dtype=eps.dtype))] if ex else eps

    def generate(self, n_episodes, per_episode, regime, seed=0):
        """Takes n_episodes random episodes (per_episode is ignored: they are returned complete) and
        renumbers them 0..n-1. The "original_episode" key stores the id in the file."""
        ds = self._load(regime)
        eps = self.episodes(regime)
        g = torch.Generator().manual_seed(seed)
        sel = eps[torch.randperm(eps.numel(), generator=g)[: min(n_episodes, eps.numel())]]
        parts = []
        for new_id, e in enumerate(sel.tolist()):
            p = subset(ds, torch.nonzero(ds["episode"] == e).flatten())
            p["original_episode"] = p["episode"].clone()
            p["episode"] = torch.full_like(p["episode"], new_id)
            parts.append(p)
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def memory_values(self, batch):
        if self.memory_keys:
            return torch.cat([batch[k].reshape(batch[k].shape[0], -1).float() for k in self.memory_keys], -1)
        return batch["scalars"]
