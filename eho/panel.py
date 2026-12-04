"""Extended blood panel (section "Extended blood panel").

1. PanelEncoder: each test present is a token (variable, value, time);
   a missing value is not imputed: there is simply no token.
2. PlasmaViscosity: η_p(b_p) = η_w exp(Σ_k s_k ψ_k(x_k)) with increasing ψ_k
   and fixed signs: + fibrinogen, globulins, triglycerides, cholesterol; − HDL.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Vocabulary by layers; extensible without retraining the rest (new embedding).
PANEL_VARIABLES = [
    # red blood cell
    "hematocrit", "mcv", "mchc", "rdw", "reticulocytes",
    # plasma proteins
    "fibrinogen", "globulins", "albumin", "total_protein",
    # lipids
    "triglycerides", "cholesterol", "ldl", "hdl",
    # metabolism
    "glucose", "hba1c", "lactate",
    # inflammation
    "crp", "esr", "wbc", "ferritin",
    # coagulation
    "platelets", "mpv", "d_dimer",
    # ions
    "magnesium", "zinc",
    # organ function (outcomes, not inputs, but they can be encoded)
    "creatinine", "egfr", "urea", "bilirubin",
    # direct measurement
    "plasma_viscosity", "elongation_index",
]
VAR_INDEX = {v: i for i, v in enumerate(PANEL_VARIABLES)}

# Sign of the effect on plasma viscosity (hemorheology literature).
PLASMA_SIGNS = {"fibrinogen": +1, "globulins": +1, "triglycerides": +1, "cholesterol": +1,
                "ldl": +1, "total_protein": +1, "hdl": -1}


class PanelEncoder(nn.Module):
    def __init__(self, d: int = 64, n_vars: int = len(PANEL_VARIABLES), n_heads: int = 4):
        super().__init__()
        self.var_emb = nn.Embedding(n_vars, d)
        self.val = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))   # (z value, Δt)
        self.query = nn.Parameter(torch.randn(1, 1, d) / d ** 0.5)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.out = nn.LayerNorm(d)

    def forward(self, var_ids, values, dt, mask):
        """var_ids, values, dt: [B, K]; mask [B, K] True = observed.

        The values must come standardized (population z-score).
        """
        tok = self.var_emb(var_ids) + self.val(torch.stack([values, dt], -1))
        q = self.query.expand(var_ids.shape[0], -1, -1)
        empty = ~mask.any(-1)
        safe_mask = mask.clone()
        safe_mask[empty, 0] = True                     # avoids NaN if there is no data at all
        o, _ = self.attn(q, tok, tok, key_padding_mask=~safe_mask)
        o = o.squeeze(1) * (~empty).float().unsqueeze(-1)
        return self.out(o)


class PlasmaViscosity(nn.Module):
    """Plasma viscosity, monotone in each component (mPa·s at 37 °C)."""

    ETA_WATER_37C = 0.69

    def __init__(self, variables=tuple(PLASMA_SIGNS), n_basis: int = 8):
        super().__init__()
        self.variables = list(variables)
        self.signs = torch.tensor([PLASMA_SIGNS[v] for v in self.variables], dtype=torch.float32)
        k = len(self.variables)
        self.raw_w = nn.Parameter(torch.full((k, n_basis), -2.0))
        self.centers = nn.Parameter(torch.linspace(-2, 2, n_basis).repeat(k, 1))
        # base adjusted so that the "average" plasma is ≈ 1.2 mPa·s (range 1.10-1.30)
        self.log_base = nn.Parameter(torch.tensor(1.2 / self.ETA_WATER_37C).log())

    def psi(self, x):
        """ψ_k(x) = Σ_b w_kb softplus(x - c_kb) - (same at x=0): increasing, ψ(0) = 0."""
        w = F.softplus(self.raw_w)
        f = (w * F.softplus(x.unsqueeze(-1) - self.centers)).sum(-1)
        f0 = (w * F.softplus(-self.centers)).sum(-1)
        return f - f0

    def forward(self, x, observed):
        """x: [B, k] standardized values; observed: [B, k] bool. Missing => contribution 0."""
        contrib = self.signs.to(x.device) * self.psi(x) * observed.float()
        return self.ETA_WATER_37C * torch.exp(self.log_base + contrib.sum(-1))
