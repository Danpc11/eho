"""Active learning: what to simulate next.

1. acquisition(): a(θ,c) = [ν(g) + κ·Var_j f_j] / cost   (fixed rule).
2. DesignPolicy: Gaussian policy trained with REINFORCE against the EHO itself
   (the simulator acts as the environment). Reward = approximate information gain
   (novelty + disagreement) minus cost. It is a simplified version of the methods
   of Bayesian experimental design with reinforcement learning (DAD, RL-DAD); replaceable by them.
"""
import math
import torch
import torch.nn as nn


@torch.no_grad()
def disagreement(model, batch):
    out = model(batch, dense=True)
    preds = torch.stack([s for (_, s) in out["per_expert"].values()], 0)   # [J,B,2]
    return preds.var(0).sum(-1) if preds.shape[0] > 1 else torch.zeros(preds.shape[1], device=preds.device)


@torch.no_grad()
def acquisition(model, candidates, kappa: float = 5.0, cost=None):
    nu = model.novelty(candidates).cpu()
    nu = torch.where(torch.isinf(nu), torch.ones_like(nu), nu)
    nu = nu - nu.min() + 1e-3                      # ν can be negative: shifted to > 0
    score = nu + kappa * disagreement(model, candidates).cpu()
    if cost is not None:
        score = score / cost                       # this way dividing by the cost favors what is cheap
    return score


def dpd_cost_proxy(H, D, gdot):
    """Relative cost of a DPD simulation: grows with the volume (D²·L) and with H."""
    return (D / 20.0) ** 2 * (0.5 + H) * (1.0 + 0.1 * torch.log1p(gdot))


class DesignPolicy(nn.Module):
    """π(ξ | context): proposes (θ, H, D, γ̇) normalized to [0,1]^7."""

    def __init__(self, d_ctx: int = 4, d_design: int = 7, width: int = 64):
        super().__init__()
        self.mu = nn.Sequential(nn.Linear(d_ctx, width), nn.Tanh(), nn.Linear(width, d_design))
        self.log_std = nn.Parameter(torch.full((d_design,), -1.0))

    def dist(self, ctx):
        return torch.distributions.Normal(self.mu(ctx), self.log_std.exp())

    def sample(self, ctx):
        d = self.dist(ctx)
        x = d.sample()
        return torch.sigmoid(x), d.log_prob(x).sum(-1)


def train_design_policy(policy, reward_fn, ctx, iters: int = 50, batch: int = 64, lr: float = 3e-3):
    """REINFORCE with a mean baseline. reward_fn(designs [B,7]) -> [B]."""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    hist = []
    for _ in range(iters):
        c = ctx.expand(batch, -1)
        xi, logp = policy.sample(c)
        r = reward_fn(xi).detach()
        loss = -((r - r.mean()) * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(r.mean()))
    return hist


# ---------------------------------------------------------------------------
# Common value for the colony: information gain (v0.4)
# ---------------------------------------------------------------------------

@torch.no_grad()
def expert_disagreement(agent, candidates):
    """Disagreement among the experts of ONE agent (its internal committee): [B].

    Variance across experts of the scalars plus that of the fields. It is an estimate of the
    agent's epistemic uncertainty, which the expert ecosystem gives for free.
    """
    agent.eval()
    out = agent(candidates, dense=True)
    S = torch.stack([s for (_, s) in out["per_expert"].values()])          # [J,B,D]
    if S.shape[0] < 2:
        return torch.zeros(S.shape[1])
    Fd = torch.stack([f for (f, _) in out["per_expert"].values()])         # [J,B,N,F]
    return (S.var(0).mean(-1) + Fd.var(0).mean((-1, -2))).cpu()


class InformationValue:
    """Value of simulating a candidate, for each agent, on an ABSOLUTE scale [0, 1].

    EIG_a(x) = ½ log(1 + Var_a(x) / σ²_a)  (Gaussian information gain), with σ²_a the
    median disagreement of the agent on already known data (reference). Then
    v_a(x) = 1 - exp(-EIG_a(x) / (2 · ½ log 2)): a typical known case is worth ≈ 0.39 and
    one 10 times more uncertain ≈ 0.82. Since the scale is absolute, the colony can
    decide that NOTHING is worth simulating (value-sensitive rule).
    """

    def __init__(self, agents):
        self.agents = agents
        self.ref = None

    def fit(self, reference):
        self.ref = torch.stack([expert_disagreement(a, reference).median().clamp(min=1e-8) for a in self.agents])
        return self

    def eig(self, candidates):
        var = torch.stack([expert_disagreement(a, candidates) for a in self.agents])   # [A,B]
        return 0.5 * torch.log1p(var / self.ref.unsqueeze(-1))

    def values(self, candidates):
        return 1.0 - torch.exp(-self.eig(candidates) / (2 * 0.5 * math.log(2.0)))


@torch.no_grad()
def _embed(agent, ds):
    _, pooled, _ = agent.embed({k: v.to(agent.device) for k, v in ds.items()})
    return pooled


class NoveltyValue:
    """Common value to choose what to simulate: calibrated NOVELTY of each agent (v0.4).

    Finding: disagreement among experts does NOT work (the experts agree overconfidently
    out of distribution: AUROC 0.0-0.46 on advection-diffusion). The novelty of the plasmodial
    memory does detect what is new (AUROC 1.00 on advection-diffusion, 0.80 on blood).

    Each agent measures novelty with its plasmodial memory (or, if it has none, with the distance to
    its 5 nearest neighbors in its representation space) and maps it to an absolute scale:
        v_a(x) = σ( 4 · (n_a(x) - q90_a) / (q90_a - q50_a) )
    where q50 and q90 are quantiles of the novelty on already known data. What is typical is worth ≈ 0.02,
    the 90th percentile of what is known is worth 0.5 and what is truly new approaches 1. This way the colony
    can decide that no candidate deserves a simulation.
    """

    def __init__(self, agents, k: int = 5):
        self.agents, self.k = agents, k
        self.refs, self.q50, self.q90 = [], None, None

    def _novelty(self, i, ds):
        a = self.agents[i]
        if a.memory is not None and a.memory.mpc is not None and len(a.memory.mpc) > 0:
            return a.novelty(ds).cpu()                             # plasmodial memory (the best signal)
        if hasattr(a, "novelty_map") and len(a.novelty_map) > 0:
            return a.map_novelty(ds).cpu()                         # fallback: novelty map
        R = self.refs[i]
        X = _embed(a, ds).cpu()
        mu, sd = R.mean(0), R.std(0) + 1e-6
        return torch.cdist((X - mu) / sd, (R - mu) / sd).topk(min(self.k, R.shape[0]), largest=False).values.mean(-1)

    def fit(self, reference):
        self.refs = [_embed(a, reference).cpu() for a in self.agents]
        n = torch.stack([self._novelty(i, reference) for i in range(len(self.agents))])
        self.q50, self.q90 = n.quantile(0.5, dim=1), n.quantile(0.9, dim=1)
        return self

    def novelty(self, candidates):
        return torch.stack([self._novelty(i, candidates) for i in range(len(self.agents))])   # [A,B]

    def values(self, candidates):
        n = self.novelty(candidates)
        scale = (self.q90 - self.q50).clamp(min=1e-6).unsqueeze(-1)
        return torch.sigmoid(4.0 * (n - self.q90.unsqueeze(-1)) / scale)

    def episode_values(self, candidates):
        """Value per candidate EPISODE (mean of its samples): [A, n_episodes], and the ids."""
        v = self.values(candidates)
        eps = candidates["episode"].unique()
        return torch.stack([v[:, candidates["episode"] == e].mean(1) for e in eps], 1), eps


# ---------------------------------------------------------------------------------------------
# v0.6: value by INSPECTION — "am I still wrong around here?"
# ---------------------------------------------------------------------------------------------

@torch.no_grad()
def inspection_errors(agent, ds, k: int = 2, seed: int = 0):
    """Inspection error per sample [B, 2] = (MAE of scalars, relative L2 of fields).
    Each sample is predicted using k OTHER labeled samples from the same episode as context,
    the same as in use. It is measured BEFORE retraining on those data: it is an honest test error."""
    agent.eval()
    g = torch.Generator().manual_seed(seed)
    B = ds["episode"].numel()
    err = torch.zeros(B, 2)
    use_ctx = k > 0 and agent.memory is not None
    for e in ds["episode"].unique():
        idx = torch.nonzero(ds["episode"] == e).flatten()
        for i in idx:
            others = idx[idx != i]
            c = others[torch.randperm(others.numel(), generator=g)[:k]]
            one = {kk: v[i.view(1)] for kk, v in ds.items()}
            ctx = {kk: v[c] for kk, v in ds.items()} if (use_ctx and c.numel()) else None
            out = agent(one, context=ctx)
            err[i, 0] = (out["scalars"].cpu() - one["scalars"]).abs().mean()
            if one["fields"].numel():
                t = one["fields"]
                err[i, 1] = torch.linalg.vector_norm(out["fields"].cpu() - t) / torch.linalg.vector_norm(t).clamp(min=1e-6)
    return err


class InspectionValue:
    """Value of simulating by RECENT ERROR in the neighborhood (v0.6).

    Problem of v0.5: as soon as the memory records the first new cases, the region stops
    looking new and the colony stops, even though the model is still wrong there. Novelty ≠ error.

    Solution, like the bee that returns to inspect the site: each simulated case is compared with
    what the agent predicted BEFORE learning it. That error is stored with the case. The value of a
    candidate x is the recent error of the nearby simulated cases (Gaussian kernel in the memory's
    key space, recomputed with the current agent):

        ê_a(x) = Σ_r w_r K(x, x_r) s_r / Σ_r w_r K(x, x_r),    c_a(x) = Σ w K / (Σ w K + 1)
        v_a^err(x) = c_a(x) · σ( 4 (ê_a(x) - q90_a) / (q90_a - q50_a) )

    s is the error normalized by the median of what is known (scalars and fields), q50 and q90 are
    quantiles of the inspection error on known data, and w_r decays per round (forgetting) so that
    what was measured after learning weighs more. It is combined with novelty as a soft "or":

        v = 1 - (1 - v^nov)(1 - v^err)

    This way the colony keeps simulating a region while the cases it has just simulated there
    keep coming out wrong, and stops when they come out right even if the region is "known".

    c_a(x) also says whether the neighborhood of x has ALREADY been inspected. The scouts (eho/twin.py)
    use that: if the colony abstains, the best candidate not yet inspected is simulated.
    Stopping requires evidence that it already predicts well, not a lack of evidence.
    """

    def __init__(self, agents, k: int = 2, decay: float = 0.5, width: float = 2.0):
        self.agents, self.k, self.decay, self.width = agents, k, decay, width
        self.records = []           # [(ds, s [A,B], weight)]

    def _score(self, E):
        """E [A,B,2] -> normalized error [A,B]."""
        has_f = bool((self.med[:, 1] > 0).all())
        s = E[..., 0] / self.med[:, :1]
        if has_f:
            s = 0.5 * (s + E[..., 1] / self.med[:, 1:])
        return s

    def _keys(self, a, ds):
        return self.agents[a]._map_key(_embed(self.agents[a], ds)).cpu()

    @torch.no_grad()
    def fit(self, reference):
        E = torch.stack([inspection_errors(m, reference, self.k) for m in self.agents])     # [A,B,2]
        self.med = E.median(1).values.clamp(min=1e-8)
        s = self._score(E)
        self.q50, self.q90 = s.quantile(0.5, dim=1), s.quantile(0.9, dim=1)
        self.h = []
        for a in range(len(self.agents)):
            K = self._keys(a, reference)
            D = torch.cdist(K, K)
            D.fill_diagonal_(float("inf"))
            self.h.append(float(D.topk(min(5, K.shape[0] - 1), largest=False).values.mean(-1).median()) * self.width)
        return self

    def register(self, ds):
        """Call with the newly simulated cases BEFORE retraining. ds: one set, or a list with
        one per agent (each simulated with its source). Returns the normalized error [A,B]."""
        self.records = [(d, s, w * self.decay) for d, s, w in self.records]
        ds = list(ds) if isinstance(ds, (list, tuple)) else [ds] * len(self.agents)
        E = torch.stack([inspection_errors(m, d, self.k) for m, d in zip(self.agents, ds)])
        s = self._score(E)
        self.records.append((ds, s, 1.0))
        return s

    @torch.no_grad()
    def values(self, candidates):
        A = len(self.agents)
        B = candidates["episode"].numel()
        if not self.records:
            self.last_conf = torch.zeros(A, B)
            return torch.zeros(A, B)
        out, confs = [], []
        for a in range(A):
            Kc = self._keys(a, candidates)
            num, den = torch.zeros(B), torch.zeros(B)
            for ds, s, w in self.records:
                Kr = self._keys(a, ds[a])
                W = w * torch.exp(-torch.cdist(Kc, Kr) ** 2 / (2 * self.h[a] ** 2))        # [B,R]
                num += W @ s[a]
                den += W.sum(1)
            e_hat = num / den.clamp(min=1e-12)
            conf = den / (den + 1.0)
            scale = (self.q90[a] - self.q50[a]).clamp(min=1e-6)
            out.append(conf * torch.sigmoid(4.0 * (e_hat - self.q90[a]) / scale))
            confs.append(conf)
        self.last_conf = torch.stack(confs)
        return torch.stack(out)

    def episode_values(self, candidates):
        v = self.values(candidates)
        eps = candidates["episode"].unique()
        ep = lambda x: torch.stack([x[:, candidates["episode"] == e].mean(1) for e in eps], 1)
        self.last_episode_conf = ep(self.last_conf)
        return ep(v), eps


class SimulationValue:
    """Total value of simulating: novelty (plasmodial memory) OR recent error (inspection)."""

    def __init__(self, agents, k: int = 2, use_error: bool = True, decay: float = 0.5):
        self.nov = NoveltyValue(agents)
        self.err = InspectionValue(agents, k=k, decay=decay) if use_error else None

    def fit(self, reference):
        self.nov.fit(reference)
        if self.err is not None:
            self.err.fit(reference)
        return self

    def refit_novelty(self, reference):
        """After retraining: recalibrate the novelty scale (the recorded errors are kept)."""
        self.nov.fit(reference)
        return self

    def register(self, ds):
        return self.err.register(ds) if self.err is not None else None

    def episode_values(self, candidates):
        vn, eps = self.nov.episode_values(candidates)
        if self.err is None:
            return vn, eps, {"novelty": vn}
        ve, _ = self.err.episode_values(candidates)
        return 1 - (1 - vn) * (1 - ve), eps, {"novelty": vn, "error": ve,
                                              "inspected": self.err.last_episode_conf}
