"""Hopfield core with energy and associative memory (section 3).

- g = ∇L(z) with L convex (layer normalization with scalar γ > 0),
  so H_L ⪰ 0 and Proposition 1 (dE/dt ≤ 0) holds.
- E = E_att (attention between tokens) + E_mem (associative memory).
- Dynamics: z <- z - α ∂E/∂g, T steps with shared weights.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyLayerNorm(nn.Module):
    """g = γ (z - z̄)/sqrt(var + ε) + δ.

    It is the gradient of L(z) = γ·sqrt(d)·sqrt(Σ_i (z_i - z̄)² + d·ε) + δ·z,
    which is convex (norm of an affine map plus a linear term),
    hence its Jacobian H_L is symmetric and PSD.
    γ is scalar and positive (softplus) to preserve convexity.
    """

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.raw_gamma = nn.Parameter(torch.tensor(0.5413))  # softplus ≈ 1
        self.delta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    @property
    def gamma(self):
        return F.softplus(self.raw_gamma)

    def forward(self, z):
        zc = z - z.mean(dim=-1, keepdim=True)
        var = (zc ** 2).mean(dim=-1, keepdim=True)
        return self.gamma * zc / torch.sqrt(var + self.eps) + self.delta


class AssociativeMemory(nn.Module):
    """Key-value memory of simulations and fossils.

    - read(q): Nadaraya-Watson regression V softmax(β K q).
    - novelty(q): ν = -(1/β) log Σ_k exp(β ξ_k·q)  (high = unseen).
    - write / consolidate: selective writing and merging by k-means.
    """

    def __init__(self, d_key: int, d_val: int, capacity: int = 4096, beta: float = 4.0):
        super().__init__()
        self.capacity, self.beta = capacity, beta
        self.register_buffer("keys", torch.zeros(0, d_key))
        self.register_buffer("vals", torch.zeros(0, d_val))
        self.register_buffer("tags", torch.zeros(0, dtype=torch.long))  # 0 = simulation, 1 = fossil

    def __len__(self):
        return self.keys.shape[0]

    def _norm(self, x):
        return F.normalize(x, dim=-1)

    def read(self, q):
        """q: [B, d] -> (values [B, d_val], weights [B, K]) ; zeros if empty."""
        if len(self) == 0:
            return q.new_zeros(q.shape[0], self.vals.shape[1]), None
        a = torch.softmax(self.beta * self._norm(q) @ self._norm(self.keys).T, dim=-1)
        return a @ self.vals, a

    def novelty(self, q):
        if len(self) == 0:
            return q.new_full((q.shape[0],), float("inf"))
        s = self.beta * self._norm(q) @ self._norm(self.keys).T
        # normalized so that ν ∈ [-1, 1 + log(K)/β]: approx. 1 - max-sim.
        return -(torch.logsumexp(s, dim=-1) - math.log(len(self))) / self.beta

    @torch.no_grad()
    def write(self, k, v, tag: int = 0):
        k, v = k.detach(), v.detach()
        self.keys = torch.cat([self.keys, k])
        self.vals = torch.cat([self.vals, v])
        self.tags = torch.cat([self.tags, torch.full((k.shape[0],), tag, dtype=torch.long, device=k.device)])
        if len(self) > self.capacity:
            self.consolidate(self.capacity // 2)

    @torch.no_grad()
    def consolidate(self, n_keep: int, iters: int = 10):
        """Merges nearby keys (k-means); fossils are kept intact."""
        fossil = self.tags == 1
        k, v = self.keys[~fossil], self.vals[~fossil]
        n_keep = max(1, min(n_keep - int(fossil.sum()), k.shape[0]))
        c_idx = torch.randperm(k.shape[0], device=k.device)[:n_keep]
        ck, cv = k[c_idx].clone(), v[c_idx].clone()
        for _ in range(iters):
            assign = torch.cdist(k, ck).argmin(dim=1)
            for j in range(n_keep):
                sel = assign == j
                if sel.any():
                    ck[j], cv[j] = k[sel].mean(0), v[sel].mean(0)
        self.keys = torch.cat([ck, self.keys[fossil]])
        self.vals = torch.cat([cv, self.vals[fossil]])
        self.tags = torch.cat([torch.zeros(n_keep, dtype=torch.long, device=k.device), self.tags[fossil]])


class EnergyHopfieldCore(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, d_head: int = 16, n_patterns: int = 64,
                 steps: int = 4, alpha: float = 0.1, beta: float | None = None, beta_xi: float = 1.0):
        super().__init__()
        self.norm = EnergyLayerNorm(d)
        self.WQ = nn.Parameter(torch.randn(n_heads, d_head, d) / math.sqrt(d))
        self.WK = nn.Parameter(torch.randn(n_heads, d_head, d) / math.sqrt(d))
        self.Xi = nn.Parameter(torch.randn(n_patterns, d) / math.sqrt(d))  # learned patterns
        self.steps, self.alpha = steps, alpha
        self.beta = beta if beta is not None else 1.0 / math.sqrt(d_head)
        self.beta_xi = beta_xi
        self.extra_keys: torch.Tensor | None = None  # keys of the external memory (optional)

    def energy(self, g: torch.Tensor) -> torch.Tensor:
        """E(g) per sample: [B]."""
        B, M, _ = g.shape
        q = torch.einsum("hkd,bmd->bhmk", self.WQ, g)
        k = torch.einsum("hkd,bmd->bhmk", self.WK, g)
        s = self.beta * q @ k.transpose(-1, -2)                       # [B,H,M,M]
        eye = torch.eye(M, dtype=torch.bool, device=g.device)
        s = s.masked_fill(eye, float("-inf"))                         # m' ≠ m
        e_att = -(1.0 / self.beta) * torch.logsumexp(s, dim=-1).sum(dim=(1, 2))
        xi = self.Xi if self.extra_keys is None else torch.cat([self.Xi, self.extra_keys])
        e_mem = -(1.0 / self.beta_xi) * torch.logsumexp(self.beta_xi * g @ xi.T, dim=-1).sum(dim=1)
        return e_att + e_mem

    step_mode = "fixed"          # "fixed" (v0.1-v0.9.6) | "armijo" (v0.9.7, evaluation only)

    @torch.no_grad()
    def _armijo_step(self, z, v, E0, rho: float = 0.5, max_halvings: int = 20):
        """Step with GUARANTEED energy descent per sample (backtracking line search).

        The energy decreases in continuous time; with a fixed step α there is no bound. Here, for each sample,
        α, α ρ, α ρ², ... are tried and the first step with E(z - α_j v) ≤ E(z) is accepted. If none satisfies it
        after max_halvings reductions, the sample does not move. Thus E_{t+1} ≤ E_t ALWAYS holds by
        construction (a verifiable property), at the cost of extra energy evaluations. Evaluation
        only: training uses the fixed step, which is differentiable end to end."""
        alpha = torch.full((z.shape[0],) + (1,) * (z.dim() - 1), float(self.alpha), device=z.device, dtype=z.dtype)
        z_new = z - alpha * v
        done = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
        for _ in range(max_halvings + 1):
            E1 = self.energy(self.norm(z_new))
            ok = E1 <= E0
            done = done | ok
            if bool(done.all()):
                break
            alpha = torch.where(done.view(alpha.shape), alpha, alpha * rho)
            z_new = torch.where(done.view(alpha.shape), z_new, z - alpha * v)
        z_new = torch.where(done.view(alpha.shape), z_new, z)             # no descent possible: do not move
        return z_new.detach().requires_grad_(True)

    def forward(self, z: torch.Tensor, return_energy: bool = False):
        energies = []
        create = self.training
        with torch.enable_grad():
            if not z.requires_grad:
                z = z.detach().requires_grad_(True)
            for _ in range(self.steps):
                g = self.norm(z)
                E = self.energy(g)
                (dEdg,) = torch.autograd.grad(E.sum(), g, create_graph=create)
                if return_energy:
                    energies.append(E.detach())
                if getattr(self, "step_mode", "fixed") == "armijo" and not create:
                    z = self._armijo_step(z, dEdg, E)
                else:
                    z = z - self.alpha * dEdg
            if return_energy:
                energies.append(self.energy(self.norm(z)).detach())
        if not create:
            z = z.detach()
        return (z, torch.stack(energies, dim=1)) if return_energy else z


class AttentionCore(nn.Module):
    """CONVENTIONAL attention core over the sliced states (v0.10.2): the ablation of the Hopfield
    core. Same interface as EnergyHopfieldCore (forward(z, return_energy), .norm, .steps), so that
    everything else in the model (slicing, memory, ecology of experts) stays identical.

    Each step is a pre-norm transformer block: multi-head attention between states and
    a per-state network. shared=True uses the same weights at every step (recurrent, like the
    Hopfield core); False (default) gives each step its own weights, which is the usual choice and what
    Transolver uses: it is the most demanding comparison for the Hopfield core. It has no energy."""

    def __init__(self, d: int, n_heads: int = 4, steps: int = 3, shared: bool = False):
        super().__init__()
        self.steps = steps
        n = 1 if shared else steps
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n))
        self.att = nn.ModuleList(nn.MultiheadAttention(d, n_heads, batch_first=True) for _ in range(n))
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(n))
        self.ff = nn.ModuleList(nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(n))
        self.norm = nn.LayerNorm(d)

    def forward(self, z: torch.Tensor, return_energy: bool = False):
        for t in range(self.steps):
            i = t % len(self.att)
            g = self.n1[i](z)
            z = z + self.att[i](g, g, g, need_weights=False)[0]
            z = z + self.ff[i](self.n2[i](z))
        return (z, None) if return_energy else z


class IdentityCore(nn.Module):
    """No core: the sliced states pass through without interacting (ablation, v0.10.2)."""

    def __init__(self, d: int):
        super().__init__()
        self.steps = 0
        self.norm = nn.LayerNorm(d)

    def forward(self, z: torch.Tensor, return_energy: bool = False):
        return (z, None) if return_energy else z
