"""Plasmodial Conductance Memory (MPC), inspired by Physarum polycephalum.

Physics (Tero et al.; Kramar and Alim, PNAS 2021; Bhattacharyya et al., PRL 2022):
the memory lives in the STRUCTURE of a flow network. Used tubes
widen and unused ones shrink.

    nodes       prototypes with key k_i and value v_i
    edges       k nearest neighbors, length ℓ_e = ||k_i - k_j||, conductance D_e
    query       injects b_i = softmax_i(β k_i·q) - 1/n   (Σ b = 0)
    flow        L(D) p = b  (Kirchhoff),   Q_e = (D_e/ℓ_e)(p_i - p_j)
    read        π_i ∝ |b_i| + ½ Σ_{e∋i} |Q_e|,   r(q) = Σ_i π_i v_i
    adaptation  dD_e/dt = 1[|Q_e| > θ] f(|Q_e|) - γ(z_e) D_e,   f(Q) = Q^μ/(1+Q^μ)
    threshold   only edges with a large signal change (less forgetting; Chatterjee et al. 2025)
    locking     bistable z_e with hysteresis: consolidates edges used in a sustained way
    habituation θ_i tracks the node's recent use; the new reaches poorly habituated nodes
    growth      new node if novelty exceeds n*; D_min > 0 preserves plasticity
    drift       keys follow the queries they receive (online k-means)

Novelty (v0.7). Up to v0.6, novelty() was 1 - maximum cosine similarity with a node (+ habituation):
a nearest-neighbor distance that used neither the flow nor the conductances. Now there are two modes:

    "cosine"       the v0.6 one (kept for the ablation and to decide when to create nodes)
    "resistance"   Kirchhoff effective resistance between the query and the network's "ground".
                   The query connects to its k nearest nodes with conductance g_j = 1/ℓ_qj;
                   each node discharges to ground with conductance γ_i = g0 (h0 + hab_i), larger where
                   habituated; the internal tubes have D_e/ℓ_e. With A = L(D) + diag(γ) and C = A⁻¹[J,J]:

                       R(q) = 1 / ( Σ_j g_j  -  gᵀ C (I + diag(g) C)⁻¹ g ),    novelty = log R(q)

                   (Schur complement + Woodbury; A is inverted once per call, each query
                   only solves a k × k system). A distant query (small g) or one that falls in a
                   region of thin, little-used tubes has a large R; one that falls on the consolidated
                   network, a small R. It is the physical quantity the plasmodium "feels".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PlasmodialMemory(nn.Module):
    def __init__(self, d_key: int, d_val: int, max_nodes: int = 512, k_nn: int = 8, beta: float = 8.0,
                 mu: float = 1.5, gamma: float = 0.05, gamma_lock: float = 0.002, dt: float = 0.5,
                 q_thresh: float = 1e-3, d_min: float = 0.05, d_on: float = 2.0, d_off: float = 0.5,
                 t_consolidate: int = 3, novelty_new: float = 0.05, key_lr: float = 0.05,
                 tau_hab: float = 20.0, novelty_mode: str = "cosine", ground: float = 10.0,
                 ground_floor: float = 0.1):
        super().__init__()
        self.cfg = dict(max_nodes=max_nodes, k_nn=k_nn, beta=beta, mu=mu, gamma=gamma, gamma_lock=gamma_lock,
                        dt=dt, q_thresh=q_thresh, d_min=d_min, d_on=d_on, d_off=d_off,
                        t_consolidate=t_consolidate, novelty_new=novelty_new, key_lr=key_lr, tau_hab=tau_hab,
                        novelty_mode=novelty_mode, ground=ground, ground_floor=ground_floor)
        self.register_buffer("keys", torch.zeros(0, d_key))
        self.register_buffer("vals", torch.zeros(0, d_val))
        self.register_buffer("pos", torch.zeros(0, d_key))        # v0.7: position without context (novelty)
        self.register_buffer("hab", torch.zeros(0))              # habituation threshold per node
        self.register_buffer("edges", torch.zeros(0, 2, dtype=torch.long))
        self.register_buffer("D", torch.zeros(0))                 # conductances
        self.register_buffer("z", torch.zeros(0, dtype=torch.bool))  # locking (consolidation)
        self.register_buffer("above", torch.zeros(0, dtype=torch.long))  # counter for hysteresis
        self.d_val = d_val

    def __len__(self):
        return self.keys.shape[0]

    @torch.no_grad()
    def reset(self):
        """Empties the network (v0.7: it is rebuilt at the end of each training run with the final encoder)."""
        dev, dk, dv = self.keys.device, self.keys.shape[1], self.vals.shape[1]
        self.keys, self.vals = torch.zeros(0, dk, device=dev), torch.zeros(0, dv, device=dev)
        self.pos, self.hab = torch.zeros(0, dk, device=dev), torch.zeros(0, device=dev)
        self.edges = torch.zeros(0, 2, dtype=torch.long, device=dev)
        self.D, self.z = torch.zeros(0, device=dev), torch.zeros(0, dtype=torch.bool, device=dev)
        self.above = torch.zeros(0, dtype=torch.long, device=dev)

    # ---------- topology ----------
    @torch.no_grad()
    def _rebuild_edges(self):
        n, c = len(self), self.cfg
        if n < 2:
            self.edges = torch.zeros(0, 2, dtype=torch.long, device=self.keys.device)
            self.D = torch.zeros(0, device=self.keys.device)
            self.z = torch.zeros(0, dtype=torch.bool, device=self.keys.device)
            self.above = torch.zeros(0, dtype=torch.long, device=self.keys.device)
            return
        old = {(int(a), int(b)): (float(d), bool(zz), int(ab))
               for (a, b), d, zz, ab in zip(self.edges.tolist(), self.D, self.z, self.above)}
        kn = F.normalize(self.keys, dim=-1)
        dist = torch.cdist(kn, kn)
        dist.fill_diagonal_(float("inf"))
        k = min(c["k_nn"], n - 1)
        nbr = dist.topk(k, largest=False).indices
        pairs = set()
        for i in range(n):
            for j in nbr[i].tolist():
                pairs.add((min(i, j), max(i, j)))
        pairs = sorted(pairs)
        dev = self.keys.device
        self.edges = torch.tensor(pairs, dtype=torch.long, device=dev)
        self.D = torch.tensor([old.get(p, (1.0, False, 0))[0] for p in pairs], device=dev)
        self.z = torch.tensor([old.get(p, (1.0, False, 0))[1] for p in pairs], dtype=torch.bool, device=dev)
        self.above = torch.tensor([old.get(p, (1.0, False, 0))[2] for p in pairs], dtype=torch.long, device=dev)

    def _lengths(self):
        kn = F.normalize(self.keys, dim=-1)
        return (kn[self.edges[:, 0]] - kn[self.edges[:, 1]]).norm(dim=-1).clamp(min=1e-3)

    # ---------- flow ----------
    def _injection(self, q):
        """b [B, n]: softmax affinity source, uniform sink; Σ b = 0."""
        a = torch.softmax(self.cfg["beta"] * F.normalize(q, dim=-1) @ F.normalize(self.keys, dim=-1).T, -1)
        return a - 1.0 / len(self), a

    def _solve(self, b):
        """Kirchhoff with conductances D: returns pressures p [B,n] and flows Q [B,E].

        It is solved in float64 with a relative regularization (fixes the pressure level
        and makes the Laplacian invertible even if the network has disconnected components).
        """
        n = len(self)
        G = (self.D / self._lengths()).double()
        i, j = self.edges[:, 0], self.edges[:, 1]
        L = torch.zeros(n, n, device=b.device, dtype=torch.float64)
        L.index_put_((i, j), -G, accumulate=True)
        L.index_put_((j, i), -G, accumulate=True)
        L.index_put_((i, i), G, accumulate=True)
        L.index_put_((j, j), G, accumulate=True)
        L = L + 1e-6 * (1.0 + float(G.max())) * torch.eye(n, device=b.device, dtype=torch.float64)
        p = torch.linalg.solve(L, b.double().T).T
        Q = G * (p[:, i] - p[:, j])
        return p.to(b.dtype), Q.to(b.dtype)

    def read(self, q: torch.Tensor):
        """q [B, d_key] -> read [B, d_val], weights π [B, n], flows Q [B, E]."""
        B = q.shape[0]
        if len(self) == 0:
            return q.new_zeros(B, self.d_val), None, None
        b, a = self._injection(q)
        if len(self) < 2 or self.edges.shape[0] == 0:
            return a @ self.vals, a, None
        _, Q = self._solve(b)
        node_flux = torch.zeros(B, len(self), device=q.device, dtype=q.dtype)
        node_flux.index_add_(1, self.edges[:, 0], Q.abs())
        node_flux.index_add_(1, self.edges[:, 1], Q.abs())
        pi = b.abs() + 0.5 * node_flux
        pi = pi / pi.sum(-1, keepdim=True).clamp(min=1e-12)
        return pi @ self.vals, pi, Q

    @torch.no_grad()
    def _pos(self):
        """Position of each node in the space of queries WITHOUT context.

        v0.7 fix: nodes are written with the episode-indexed key (input +
        context descriptor), but a candidate's novelty is queried without context (it has no
        labels). Comparing one with the other mixed two spaces and sank the AUROC (blood 0.64
        vs 0.98 for kNN in the same space). Now each node also stores its position without
        context, which is moved, merged and created just like the key."""
        pos = getattr(self, "pos", None)
        return pos if (pos is not None and pos.shape[0] == len(self)) else self.keys

    def cosine_novelty(self, q, space: str = "pos"):
        """v0.6 novelty: lack of affinity + poorly habituated nodes (1 - max. cosine + habituation).
        space="key" is used to decide whether to create a node; space="pos" for a candidate's novelty."""
        if len(self) == 0:
            return torch.ones(q.shape[0], device=q.device)
        ref = self._pos() if space == "pos" else self.keys
        sim = F.normalize(q, dim=-1) @ F.normalize(ref, dim=-1).T
        a = torch.softmax(self.cfg["beta"] * sim, -1)
        unhab = (a * (1.0 - self.hab.clamp(0, 1))).sum(-1)
        return (1.0 - sim.max(-1).values) + 0.1 * unhab

    @torch.no_grad()
    def resistance_novelty(self, q):
        """log of the effective resistance query → ground (see the module header)."""
        n, c = len(self), self.cfg
        if n < 2 or self.edges.shape[0] == 0:
            return self.cosine_novelty(q)
        dev = q.device
        kn = F.normalize(self._pos(), dim=-1).double()
        qn = F.normalize(q, dim=-1).double()
        # grounded network: A = L(D) + diag(γ), positive definite
        G = (self.D / self._lengths()).double()
        i, j = self.edges[:, 0], self.edges[:, 1]
        A = torch.zeros(n, n, device=dev, dtype=torch.float64)
        A.index_put_((i, j), -G, accumulate=True)
        A.index_put_((j, i), -G, accumulate=True)
        A.index_put_((i, i), G, accumulate=True)
        A.index_put_((j, j), G, accumulate=True)
        gam = c["ground"] * (c["ground_floor"] + self.hab.clamp(0, 1).double())
        A = A + torch.diag(gam)
        Ainv = torch.linalg.inv(A)
        # connection of each query to its k nearest nodes
        k = min(c["k_nn"], n)
        dist = torch.cdist(qn, kn)                                        # [B, n]
        dJ, J = dist.topk(k, largest=False)                               # [B, k]
        g = 1.0 / dJ.clamp(min=1e-3)                                      # [B, k]
        C = Ainv[J.unsqueeze(-1), J.unsqueeze(-2)]                        # [B, k, k]
        I = torch.eye(k, device=dev, dtype=torch.float64).expand_as(C)
        y = torch.linalg.solve(I + g.unsqueeze(-1) * C, g.unsqueeze(-1))  # (I + diag(g) C) y = g
        val = (g.unsqueeze(-2) @ C @ y).squeeze(-1).squeeze(-1)           # gᵀ C y
        R = 1.0 / (g.sum(-1) - val).clamp(min=1e-12)
        return R.log().to(q.dtype)

    @torch.no_grad()
    def energy_novelty(self, q, beta: float | None = None):
        """CA1-type mismatch (v0.8): modern Hopfield energy of the query against the nodes,
            E(q) = -(1/β) log Σ_i exp(β cos(q, pos_i)) + (1/β) log n.
        CA1 compares what arrives (entorhinal cortex) with what the memory completes (CA3); a high
        energy means that no stored pattern explains the input. Unlike the nearest neighbor,
        it sums the evidence of ALL similar nodes (density), not just that of the closest one.
        In machine learning: Zhang et al., ICLR 2023 (Hopfield energy for OOD detection)."""
        if len(self) == 0:
            return torch.ones(q.shape[0], device=q.device)
        import math
        b = beta or self.cfg["beta"]
        sim = F.normalize(q, dim=-1) @ F.normalize(self._pos(), dim=-1).T
        return -(torch.logsumexp(b * sim, -1) - math.log(len(self))) / b

    @torch.no_grad()
    def novelty(self, q, mode: str | None = None):
        mode = mode or self.cfg.get("novelty_mode", "cosine")
        if mode == "resistance":
            return self.resistance_novelty(q)
        if mode == "cosine":
            return self.cosine_novelty(q)
        if mode == "energy":
            return self.energy_novelty(q)
        raise ValueError(f"unknown novelty mode: {mode}")

    # ---------- writing and adaptation ----------
    @torch.no_grad()
    def write(self, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor | None = None):
        """Records a batch: creates nodes for the new, adapts conductances, moves keys, habituates.
        pos: position without context of each sample (default, the key itself)."""
        k, v = k.detach(), v.detach()
        pos = k if pos is None else pos.detach()
        if not (torch.isfinite(k).all() and torch.isfinite(v).all()):
            return {"new_data": 0, "omitted": True}
        c = self.cfg
        if len(self) == 0:
            self._add_nodes(k[:1], v[:1], pos[:1])
            k, v, pos = k[1:], v[1:], pos[1:]
            if k.shape[0] == 0:
                return {"new_data": 1}
        nov = self.cosine_novelty(k, space="key")
        new = nov > c["novelty_new"]
        # within the same batch, do not create two nearly identical nodes
        if new.sum() > 1:
            kn = F.normalize(k[new], dim=-1)
            sim = kn @ kn.T
            keep = torch.ones(kn.shape[0], dtype=torch.bool, device=k.device)
            for a in range(kn.shape[0]):
                if keep[a]:
                    dup = (sim[a] > 1 - c["novelty_new"]) & (torch.arange(kn.shape[0], device=k.device) > a)
                    keep &= ~dup
            idx_new = torch.nonzero(new).flatten()
            new = torch.zeros_like(new)
            new[idx_new[keep]] = True
        n_new = 0
        if new.any():
            idx = torch.nonzero(new).flatten()[: max(1, c["max_nodes"] // 8)]
            room = c["max_nodes"] - len(self)
            if room < idx.numel():
                self._merge_closest(idx.numel() - room)          # full: merge instead of stopping growth
            self._add_nodes(k[idx], v[idx], pos[idx])
            n_new = int(idx.numel())
        old = ~new
        if old.any():
            ko, vo, po = k[old], v[old], pos[old]
            _, pi, Q = self.read(ko)
            # drift of keys and values toward what each node receives
            w = pi / pi.sum(0, keepdim=True).clamp(min=1e-12)          # [B, n] normalized per node
            mass = pi.sum(0)
            upd = (mass > 1e-3).float().unsqueeze(-1) * c["key_lr"]
            self.keys.mul_(1 - upd).add_(upd * (w.T @ ko))
            self.vals.mul_(1 - upd).add_(upd * (w.T @ vo))
            if self._pos() is not self.keys:
                self.pos.mul_(1 - upd).add_(upd * (w.T @ po))
            # habituation
            use = mass / mass.max().clamp(min=1e-12)
            self.hab.add_((use - self.hab) / c["tau_hab"])
            if Q is not None and torch.isfinite(Q).all():
                self._adapt(Q.abs().mean(0))
        return {"new_data": n_new}

    @torch.no_grad()
    def _adapt(self, Qm):
        c = self.cfg
        Qn = Qm / Qm.max().clamp(min=1e-12)                             # relative flow
        f = Qn ** c["mu"] / (1 + Qn ** c["mu"])
        gate = (Qm > c["q_thresh"]).float()
        gam = torch.where(self.z, torch.full_like(self.D, c["gamma_lock"]), torch.full_like(self.D, c["gamma"]))
        self.D.add_(c["dt"] * (gate * f - gam * self.D)).clamp_(min=c["d_min"])
        # bistable locking with hysteresis and spaced consolidation (counts sustained writes)
        self.above = torch.where(self.D > c["d_on"], self.above + 1, torch.zeros_like(self.above))
        self.z = (self.z | (self.above >= c["t_consolidate"])) & (self.D > c["d_off"])

    @torch.no_grad()
    def _merge_closest(self, n_merge: int):
        """Merges the most similar node pairs (unlocked) to free n_merge slots.
        A full map that stops growing declares everything 'known' (seen in v0.4)."""
        for _ in range(n_merge):
            kn = F.normalize(self.keys, dim=-1)
            sim = kn @ kn.T
            sim.fill_diagonal_(-2.0)
            i, j = divmod(int(sim.argmax()), sim.shape[1])
            self.keys[i] = 0.5 * (self.keys[i] + self.keys[j])
            self.vals[i] = 0.5 * (self.vals[i] + self.vals[j])
            has_pos = self._pos() is not self.keys
            if has_pos:
                self.pos[i] = 0.5 * (self.pos[i] + self.pos[j])
            self.hab[i] = torch.maximum(self.hab[i], self.hab[j])
            keep = torch.ones(len(self), dtype=torch.bool, device=self.keys.device)
            keep[j] = False
            self.keys, self.vals, self.hab = self.keys[keep], self.vals[keep], self.hab[keep]
            if has_pos:
                self.pos = self.pos[keep]
            # edges: keep those that do not touch j and reindex
            e = self.edges
            ok = (e != j).all(-1)
            e = e[ok]
            e = e - (e > j).long()
            self.edges, self.D, self.z, self.above = e, self.D[ok], self.z[ok], self.above[ok]
        self._rebuild_edges()

    @torch.no_grad()
    def _add_nodes(self, k, v, p=None):
        if getattr(self, "pos", None) is not None and self.pos.shape[0] == len(self):
            self.pos = torch.cat([self.pos, k if p is None else p])
        self.keys = torch.cat([self.keys, k])
        self.vals = torch.cat([self.vals, v])
        self.hab = torch.cat([self.hab, torch.zeros(k.shape[0], device=k.device)])
        self._rebuild_edges()

    def stats(self):
        return {"nodes": len(self), "edges": int(self.edges.shape[0]),
                "blocked": int(self.z.sum()) if self.z.numel() else 0,
                "D_mean": float(self.D.mean()) if self.D.numel() else 0.0}


class NoveltyMap(nn.Module):
    """Novelty map: each agent's "where I have been" (v0.5).

    It is the part of the plasmodial memory that only stores positions (keys), without solving
    flows, so it is cheap and admits many more nodes. A node is created when what is seen is
    far from everything before (1 - maximum cosine similarity > threshold). When it fills up, the
    two most similar nodes are merged instead of it stopping growth: in this way a full map does not
    declare everything "known", which is what happened in v0.4 (plasmodial memory at capacity).
    """

    def __init__(self, d_key: int, max_nodes: int = 4096, thresh: float = 0.02):
        super().__init__()
        self.max_nodes, self.thresh = max_nodes, thresh
        self.register_buffer("keys", torch.zeros(0, d_key))
        self.register_buffer("counts", torch.zeros(0))

    def __len__(self):
        return self.keys.shape[0]

    @torch.no_grad()
    def reset(self):
        self.keys = torch.zeros(0, self.keys.shape[1], device=self.keys.device)
        self.counts = torch.zeros(0, device=self.keys.device)

    @torch.no_grad()
    def novelty(self, q):
        if len(self) == 0:
            return torch.ones(q.shape[0], device=q.device)
        sim = F.normalize(q, dim=-1) @ F.normalize(self.keys, dim=-1).T
        return 1.0 - sim.max(-1).values

    @torch.no_grad()
    def write(self, k):
        k = k.detach()
        if not torch.isfinite(k).all():
            return 0
        added = 0
        for chunk in k.split(256):
            nov = self.novelty(chunk)
            new = chunk[nov > self.thresh]
            if new.shape[0]:
                # deduplicate within the batch
                kn = F.normalize(new, dim=-1)
                keep = torch.ones(new.shape[0], dtype=torch.bool, device=k.device)
                sim = kn @ kn.T
                for a in range(new.shape[0]):
                    if keep[a]:
                        keep &= ~((sim[a] > 1 - self.thresh) & (torch.arange(new.shape[0], device=k.device) > a))
                new = new[keep]
                self.keys = torch.cat([self.keys, new])
                self.counts = torch.cat([self.counts, torch.ones(new.shape[0], device=k.device)])
                added += new.shape[0]
            while len(self) > self.max_nodes:
                self._merge_closest()
        return added

    @torch.no_grad()
    def _merge_closest(self):
        kn = F.normalize(self.keys, dim=-1)
        sim = kn @ kn.T
        sim.fill_diagonal_(-2.0)
        i, j = divmod(int(sim.argmax()), sim.shape[1])
        w = self.counts[i] / (self.counts[i] + self.counts[j])
        self.keys[i] = w * self.keys[i] + (1 - w) * self.keys[j]
        self.counts[i] += self.counts[j]
        keep = torch.ones(len(self), dtype=torch.bool, device=self.keys.device)
        keep[j] = False
        self.keys, self.counts = self.keys[keep], self.counts[keep]
