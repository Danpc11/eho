"""Titans-style long-term neural memory (Behrouz et al., NeurIPS 2025).

The memory is a small network M whose parameters are updated AT USE TIME,
without the model's optimizer, minimizing the associative loss ℓ = ||M(k) - v||².

    surprise      g_t = ∇_M ℓ(M_{t-1}; k_t, v_t)
    momentum      S_t = η S_{t-1} - θ g_t          (past + momentary surprise)
    forgetting    M_t = (1 - α) M_{t-1} + S_t      (decay = adaptive forgetting)

What is surprising (large gradient) is recorded more strongly. The key and value projections
are learned by the outer model by gradient; here the first-order approximation is used
(no backpropagation through the internal updates of M).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralLTM(nn.Module):
    def __init__(self, d_key: int, d_val: int, width: int = 64, eta: float = 0.9,
                 theta: float = 0.05, alpha: float = 0.001, max_grad: float = 10.0):
        super().__init__()
        self.eta, self.theta, self.alpha, self.max_grad = eta, theta, alpha, max_grad
        shapes = [(width, d_key), (width,), (d_val, width), (d_val,)]
        init = [torch.randn(s) * (0.5 / s[-1] ** 0.5) if len(s) == 2 else torch.zeros(s) for s in shapes]
        for i, t in enumerate(init):
            self.register_buffer(f"w{i}", t)
            self.register_buffer(f"s{i}", torch.zeros_like(t))
        self.register_buffer("n_writes", torch.zeros((), dtype=torch.long))
        self.last_surprise = 0.0

    def _params(self):
        return [getattr(self, f"w{i}") for i in range(4)]

    @staticmethod
    def _fwd(params, k):
        w0, b0, w1, b1 = params
        return F.silu(k @ w0.T + b0) @ w1.T + b1

    def read(self, q: torch.Tensor) -> torch.Tensor:
        """Read without modifying the memory. q: [B, d_key] -> [B, d_val]."""
        return self._fwd([p.detach() for p in self._params()], q)

    @torch.no_grad()
    def write(self, k: torch.Tensor, v: torch.Tensor, steps: int = 1) -> float:
        """Records (k, v) pairs. Returns the mean surprise (gradient norm)."""
        k, v = k.detach(), v.detach()
        surprise = 0.0
        for _ in range(steps):
            with torch.enable_grad():
                params = [p.clone().requires_grad_(True) for p in self._params()]
                loss = ((self._fwd(params, k) - v) ** 2).sum(-1).mean()
                grads = torch.autograd.grad(loss, params)
            surprise = float(sum(g.pow(2).sum() for g in grads).sqrt())
            if not torch.isfinite(torch.tensor(surprise)):
                break
            scale = min(1.0, self.max_grad / max(surprise, 1e-12))   # clipping: bounded surprise
            grads = [g * scale for g in grads]
            for i, g in enumerate(grads):
                S = getattr(self, f"s{i}")
                S.mul_(self.eta).add_(g, alpha=-self.theta)
                W = getattr(self, f"w{i}")
                W.mul_(1 - self.alpha).add_(S)
        self.n_writes += 1
        self.last_surprise = surprise
        return surprise

    @torch.no_grad()
    def surprise(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Per-sample associative error (surprise without writing): [B]."""
        return ((self.read(k) - v) ** 2).sum(-1)

    @torch.no_grad()
    def reset(self):
        for i in range(4):
            getattr(self, f"s{i}").zero_()
