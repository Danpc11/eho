"""Template written by `python -m eho new-domain <name>`.

The example works as is (a damped oscillator: each episode is a "system" with hidden damping) so it can
be trained right away and then replaced by the real problem: another disease, fluid or material.
"""

TEMPLATE = '''"""Domain {name} for EHO.

WHAT AN EPISODE IS: a set of samples that share HIDDEN parameters (a patient, a fluid, a material).
The model learns to infer them from a few examples.

Replace `generate` with your simulator or with code that reads your data, and adjust the dimensions.
For data you already have on disk `generate` is not needed: save a dict of tensors with torch.save(...)
in the format below and point to it in the configuration (training_data).

Format (B samples, N tokens per sample):
    points   [B, N, d_point]   per-token inputs (nodes, particles, times, genes...)
    cond     [B, d_cond]       VISIBLE conditions of the measurement
    fields   [B, N, n_fields]  per-token output (n_fields may be 0: tensor [B, N, 0])
    scalars  [B, n_scalars]    global outputs
    episode  [B]               episode id (integer)
"""
import math
import torch

from eho.domains import Domain, register_domain


@register_domain("{name}")
class {cls_name}(Domain):
    name = "{name}"
    d_point = 2          # per token: (t, input signal)
    d_cond = 1           # visible: excitation frequency
    n_fields = 1         # per-token output: response x(t)
    n_scalars = 2        # global outputs: mean energy, peak
    expert = "generic"
    regimes = ["low", "high"]

    RANGES = {{"low": (0.1, 0.4), "high": (0.6, 1.2), "new": (2.0, 3.0)}}   # hidden damping

    def __init__(self, n_points: int = 64):
        self.n_points = n_points

    def generate(self, n_episodes, per_episode, regime, seed=0):
        g = torch.Generator().manual_seed(seed)
        lo, hi = self.RANGES[regime]
        n = n_episodes * per_episode
        zeta = (lo + (hi - lo) * torch.rand(n_episodes, generator=g)).repeat_interleave(per_episode)
        w = 4 + 8 * torch.rand(n, generator=g)                                   # visible
        t = torch.linspace(0, 1, self.n_points)
        u = torch.sin(2 * math.pi * 3 * t).expand(n, -1)                         # input
        x = torch.exp(-zeta.view(-1, 1) * w.view(-1, 1) * t) * torch.cos(w.view(-1, 1) * t)
        pts = torch.stack([t.expand(n, -1), u], -1)
        scal = torch.stack([x.pow(2).mean(-1), x.abs().amax(-1)], -1)
        return {{"points": pts, "cond": (w / 12).unsqueeze(-1), "fields": x.unsqueeze(-1),
                "scalars": scal, "episode": torch.arange(n_episodes).repeat_interleave(per_episode)}}

    # Optional: what is stored in memory (by default, the scalars). Best if they are quantities that
    # reveal the hidden parameters of the episode.
    # def memory_values(self, batch):
    #     return batch["scalars"]

    # Optional: physical constraints on the outputs (e.g. positivity).
    def postprocess(self, scalars):
        return torch.nn.functional.softplus(scalars)
'''

CONFIG = '''name: {name}
domain:
  name: "{module}:{cls_name}"
  params: {{}}
  regimes: [low, high]
  episodes_per_regime: 40
  samples_per_episode: 8
colony:
  n_agents: 4
training:
  epochs: 30
  device: auto
active:
  budget: 4
'''
