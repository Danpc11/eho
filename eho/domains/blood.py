"""Blood domain: each episode is a PATIENT with unknown red blood cell mechanics θ.

Visible: hematocrit H (of the patient), diameter D and shear rate γ̇ (of the measurement).
Hidden: θ = (stiffness, aggregation, volume, plasma). The model must infer them from a few
examples of the same patient, as would happen with a few laboratory measurements.
"""
import math
import torch

from .base import Domain, register_domain
from ..data.synthetic import sample_theta, ground_truth


@register_domain("blood")
class Blood(Domain):
    name = "blood"
    d_point = 3
    d_cond = 3
    n_fields = 2
    n_scalars = 2
    expert = "blood"
    extra_key = "gdot"
    regimes = ["healthy", "prediabetes", "t2d"]

    def __init__(self, theta_visible: bool = False, n_points: int = 96, simulator: str = "quemada",
                 D_range=(6.0, 60.0), H_range=(0.25, 0.50)):
        """simulator: "quemada" | "carreau" | "real" (see data/synthetic.py).
        D_range: diameter range [μm]; outside (6, 60) it is a new geometry.
        H_range: hematocrit range; (0.55, 0.70) represents polycythemia (hyperviscosity)."""
        self.theta_visible = theta_visible
        self.n_points = n_points
        self.simulator = simulator
        self.D_range = D_range
        self.H_range = H_range
        if theta_visible:
            self.d_cond = 7

    def generate(self, n_episodes, per_episode, regime, seed=0):
        torch.manual_seed(seed)
        theta = sample_theta(n_episodes, regime).repeat_interleave(per_episode, 0)
        h0, h1 = self.H_range
        H = (h0 + (h1 - h0) * torch.rand(n_episodes)).repeat_interleave(per_episode)
        n = n_episodes * per_episode
        d0, d1 = self.D_range
        D = torch.exp(math.log(d0) + (math.log(d1) - math.log(d0)) * torch.rand(n))
        g = torch.exp(math.log(500.0) * torch.rand(n))
        pts, f, s = ground_truth(theta, H, D, g, self.n_points, simulator=self.simulator)
        vis = torch.stack([(H - 0.375) / 0.07, (D.log() - math.log(19.0)) / 0.7, (g.log() - math.log(22.0)) / 1.8], -1)
        cond = torch.cat([theta, vis], -1) if self.theta_visible else vis
        return {"points": pts, "cond": cond, "fields": f, "scalars": s, "gdot": g,
                "episode": torch.arange(n_episodes).repeat_interleave(per_episode), "theta": theta}

    def postprocess(self, scalars):
        return torch.stack([scalars[:, 0].clamp(min=0.0), scalars[:, 1].clamp(0.0, 1.0)], -1)
