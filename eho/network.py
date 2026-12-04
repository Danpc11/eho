"""Microvascular network with exact conservation (section 6).

- Kirchhoff: (B R⁻¹ Bᵀ) p = b, solved with a differentiable linear solver.
  Plasma mass is conserved to machine precision.
- Phase separation at diverging bifurcations: Pries logistic law
  + neural correction ψ_net (initialized to zero); F_β = 1 - F_α,
  so the number of red blood cells is also conserved exactly.
- Hematocrit-resistance coupling by fixed point.

Units: diameters in μm, lengths in μm, arbitrary pressures.
"""
import math
import torch
import torch.nn as nn


def pries_in_vitro_relative_viscosity(D_um: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Fåhræus-Lindqvist effect, in vitro fit of Pries et al. (1992)."""
    eta45 = 220.0 * torch.exp(-1.3 * D_um) + 3.2 - 2.44 * torch.exp(-0.06 * D_um ** 0.645)
    sig = 1.0 / (1.0 + 1e-11 * D_um ** 12)
    C = (0.8 + torch.exp(-0.075 * D_um)) * (-1.0 + sig) + sig
    return 1.0 + (eta45 - 1.0) * ((1.0 - H) ** C - 1.0) / ((1.0 - 0.45) ** C - 1.0)


class PhaseSeparation(nn.Module):
    """Fraction of cells that goes to branch α at a diverging bifurcation."""

    def __init__(self, d_theta: int = 0, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 + d_theta, width), nn.Tanh(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, FQ_a, D_a, D_b, D_f, H_f, theta=None):
        Df = D_f.clamp(min=1.0)
        X0 = (0.964 * (1 - H_f) / Df).clamp(max=0.45)
        A = -13.29 * ((D_a ** 2 / D_b ** 2 - 1) / (D_a ** 2 / D_b ** 2 + 1)) * (1 - H_f) / Df
        Bp = 1 + 6.98 * (1 - H_f) / Df
        x = ((FQ_a - X0) / (1 - 2 * X0)).clamp(1e-4, 1 - 1e-4)
        feats = torch.stack([FQ_a, D_a / Df, D_b / Df, H_f], -1)
        if theta is not None:
            feats = torch.cat([feats, theta.expand(feats.shape[0], -1)], -1)
        logit = A + Bp * torch.log(x / (1 - x)) + self.net(feats).squeeze(-1)
        F_a = torch.sigmoid(logit)
        # plasma skimming zones: no cells if FQ < X0, all if FQ > 1 - X0
        F_a = torch.where(FQ_a <= X0, torch.zeros_like(F_a), F_a)
        F_a = torch.where(FQ_a >= 1 - X0, torch.ones_like(F_a), F_a)
        return F_a


class MicrovascularNetwork:
    """Directed graph by construction: edges[e] = (i, j)."""

    def __init__(self, n_nodes, edges, lengths_um, diams_um, p_boundary: dict, H_inlet: dict):
        # validations (v0.9.4)
        if any(float(d) <= 0 for d in diams_um) or any(float(l) <= 0 for l in lengths_um):
            raise ValueError("MicrovascularNetwork: diameters and lengths must be positive")
        if any(not (0.0 <= float(h) <= 0.95) for h in H_inlet.values()):
            raise ValueError("MicrovascularNetwork: inlet hematocrit outside [0, 0.95]")
        if len(p_boundary) < 2:
            raise ValueError("MicrovascularNetwork: at least two nodes with imposed pressure are needed")
        # v0.9.6: each connected component needs at least one node with pressure; otherwise its pressure is
        # undetermined and the linear system is singular
        parent = list(range(n_nodes))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in edges:
            parent[root(int(a))] = root(int(b))
        with_pressure = {root(int(i)) for i in p_boundary}
        loose = sorted({root(i) for i in range(n_nodes)} - with_pressure)
        if loose:
            raise ValueError(f"MicrovascularNetwork: {len(loose)} network component(s) without any node with imposed pressure")
        self.n_nodes = n_nodes
        self.edges = torch.as_tensor(edges, dtype=torch.long)
        self.L = torch.as_tensor(lengths_um, dtype=torch.float64)
        self.D = torch.as_tensor(diams_um, dtype=torch.float64)
        self.pb = p_boundary                      # {node: pressure}
        self.H_in = H_inlet                       # {inlet node: hematocrit}
        E = self.edges.shape[0]
        self.Bmat = torch.zeros(n_nodes, E, dtype=torch.float64)
        self.Bmat[self.edges[:, 0], torch.arange(E)] = 1.0
        self.Bmat[self.edges[:, 1], torch.arange(E)] = -1.0

    def solve_flow(self, eta_rel: torch.Tensor):
        """Poiseuille Q_e with exact Kirchhoff. eta_rel [E]."""
        G = math.pi * self.D ** 4 / (128.0 * eta_rel * self.L)          # conductance
        K = self.Bmat @ torch.diag(G) @ self.Bmat.T                       # weighted Laplacian
        n = self.n_nodes
        bnodes = torch.tensor(sorted(self.pb), dtype=torch.long)
        inner = torch.tensor([i for i in range(n) if i not in self.pb], dtype=torch.long)
        p = torch.zeros(n, dtype=torch.float64)
        p[bnodes] = torch.tensor([self.pb[i] for i in sorted(self.pb)], dtype=torch.float64)
        rhs = -K[inner][:, bnodes] @ p[bnodes]
        p_in = torch.linalg.solve(K[inner][:, inner], rhs)
        p = p.index_put((inner,), p_in)
        Q = G * (self.Bmat.T @ p)                                         # Q_e = G_e (p_i - p_j)
        return p, Q

    def apparent_shear(self, Q):
        """Apparent wall shear rate in a tube, γ̇ = 32 |Q| / (π D³).

        UNITS (v0.9.7). The solver works in internal units: lengths and diameters in µm,
        viscosity RELATIVE to plasma and pressure in the unit of `p_boundary`. With them,
        Q_internal = π D⁴ ΔP / (128 η_rel L) [µm³ · pressure unit]. The physical flow rate is
        Q = Q_internal / μ_plasma: with ΔP in Pa and μ_plasma in Pa·s, Q is in µm³/s and γ̇ in s⁻¹.
        That is why `shear_scale` must be 1 / μ_plasma in those units (≈ 833 for μ_plasma = 1.2 mPa·s).
        With shear_scale = 1 the shear is in internal units and is NOT comparable with s⁻¹."""
        return self.shear_scale * 32.0 * Q.abs() / (math.pi * self.D ** 3)

    shear_scale = 1.0

    def solve(self, viscosity_fn, phase_sep: PhaseSeparation, iters: int = 100, theta=None, tol: float = 1e-6,
              shear_coupled: bool = False, shear0: float = 100.0, shear_scale: float | None = None):
        """shear_coupled (v0.9.5): viscosity_fn(D, H, γ̇) receives the LOCAL shear of each vessel, computed
        with the flow rate of the previous iteration; viscosity, flow, hematocrit and shear converge together
        (non-Newtonian blood). Without this, viscosity_fn(D, H) uses the shear set by the caller."""
        if shear_scale is not None:
            self.shear_scale = float(shear_scale)
        if shear_coupled:
            base_fn, state = viscosity_fn, {"Q": None}

            def viscosity_fn(D, H):
                g = torch.full_like(D, shear0) if state["Q"] is None else self.apparent_shear(state["Q"])
                return base_fn(D, H, g)
        """Fixed point hematocrit ↔ resistance. Returns a dict with Q, H, p and residuals."""
        E = self.edges.shape[0]
        H = torch.full((E,), float(next(iter(self.H_in.values()))), dtype=torch.float64)
        converged, n_it, delta = False, 0, float("inf")
        Q_prev, eta_prev, r_Q, r_eta = None, None, float("inf"), float("inf")
        for n_it in range(1, iters + 1):
            eta = viscosity_fn(self.D, H)
            self._check_viscosity(eta)
            p, Q = self.solve_flow(eta)
            if shear_coupled:                      # damped, like H: avoids oscillation with strong shear thinning
                state["Q"] = Q if state["Q"] is None else 0.5 * state["Q"] + 0.5 * Q
            H_new, rbc = self._propagate_hematocrit(Q, phase_sep, theta)
            delta = float(torch.max(torch.abs(H_new - H)).detach())
            # v0.9.7: with coupled shear it is not enough for H to stop changing (in a vessel without
            # bifurcations H is constant and the solver "converged" in 1 iteration with 10.8 % error in
            # the flow rate). Flow rate and viscosity are also required to have stopped changing.
            if Q_prev is not None:
                r_Q = float(((Q - Q_prev).abs().max() / (Q_prev.abs().max() + 1e-300)).detach())
                r_eta = float(((eta - eta_prev).abs().max() / (eta_prev.abs().max() + 1e-300)).detach())
            Q_prev, eta_prev = Q, eta
            if delta < tol and (not shear_coupled or (r_Q < tol and r_eta < tol)):
                H, converged = H_new, True
                break
            H = 0.5 * H + 0.5 * H_new
        H_prev = H
        eta_end = viscosity_fn(self.D, H)
        self._check_viscosity(eta_end)
        p, Q = self.solve_flow(eta_end)
        # flow residual: the returned flow rate vs that of the last iteration (same viscosity if converged)
        r_Q_end = float(((Q - Q_prev).abs().max() / (Q_prev.abs().max() + 1e-300)).detach()) if Q_prev is not None else 0.0
        dP = p[self.edges[:, 0]] - p[self.edges[:, 1]]
        dissipation = float((Q * dP).sum().detach())
        H, rbc = self._propagate_hematocrit(Q, phase_sep, theta)
        # constitutive residual (v0.9.4): Q was computed with the H of the previous iteration; r_H measures how much
        # it differs from the returned H. valid = converged, no unresolved edges and both residuals small
        r_H = float((H - H_prev).abs().max().detach())
        # v0.9.3: diagnostics. identity = max |Q_rbc - H Q| (must be ~0); unresolved = edges that
        # hematocrit did not reach (source node without assigned H, or a cycle); converged = fixed point reached
        return {"p": p, "Q": Q, "H": H, "rbc_flux": rbc,
                "mass_residual": self.node_residual(Q), "rbc_residual": self.node_residual(rbc),
                "converged": converged, "iterations": n_it, "final_H_change": delta,
                "rbc_identity": float((rbc - H * Q).abs().max().detach()),
                "constitutive_residual": r_H,
                "unresolved": int(self._unresolved), "H_max": self.H_MAX,
                "flow_residual": r_Q_end, "dissipation": dissipation,
                "viscosity_min": float(eta_end.min().detach()),
                **self._validity(p, Q, H, rbc, converged, r_H, tol, r_Q_end if shear_coupled else 0.0,
                                dissipation, eta_end)}

    @staticmethod
    def _check_viscosity(eta):
        """v0.9.7: physical contract of the constitutive law. A zero, negative or non-finite viscosity
        makes the flow go against the pressure gradient; before, it was accepted and marked valid."""
        if not bool(torch.isfinite(eta).all()) or float(eta.min().detach()) <= 0:
            raise ValueError("MicrovascularNetwork: the viscosity must be finite and strictly positive "
                             f"(minimum received: {float(eta.min().detach()):.3g})")

    def _validity(self, p, Q, H, rbc, converged, r_H, tol, r_Q=0.0, dissipation=0.0, eta=None):
        """v0.9.5: a solution is valid only if it satisfies EVERYTHING: converged, nothing left unresolved,
        finite variables, hematocrit in [0, H_MAX], conservation of volume and of cells at the
        internal nodes, identity Q_rbc = H Q and constitutive consistency."""
        finite = bool(all(torch.isfinite(x).all() for x in (p, Q, H, rbc)))
        mx = lambda x: float(x.abs().max().detach()) if x.numel() else 0.0      # network without internal nodes
        sc_q = float(Q.abs().max().detach()) + 1e-300
        sc_r = float(rbc.abs().max().detach()) + 1e-300
        checks = {
            "converged": bool(converged), "solved": self._unresolved == 0, "finite": finite,
            "H_in_range": finite and float(H.min().detach()) >= -1e-9 and float(H.max().detach()) <= self.H_MAX + 1e-6,
            "conserves_volume": finite and mx(self.node_residual(Q)) <= 1e-6 * sc_q,
            "conserves_cells": finite and mx(self.node_residual(rbc)) <= 1e-6 * sc_r,
            "identity": finite and float((rbc - H * Q).abs().max().detach()) <= 1e-9 * sc_q,
            "constitutive": r_H < 10 * tol,
            "consistent_flow": r_Q < 10 * tol,                  # shear-viscosity-flow rate at their fixed point
            "nonnegative_dissipation": dissipation >= -1e-9 * (abs(dissipation) + 1.0),   # Σ Q ΔP ≥ 0
            "positive_viscosity": eta is None or (bool(torch.isfinite(eta).all()) and float(eta.min().detach()) > 0),
        }
        return {"valid": all(checks.values()), "checks": checks,
                "H_min": float(H.min().detach()) if finite else float("nan"),
                "H_max": float(H.max().detach()) if finite else float("nan")}

    def node_residual(self, flux):
        """Σ inflows - Σ outflows at internal nodes (must be ~0)."""
        inner = [i for i in range(self.n_nodes) if i not in self.pb]
        return (self.Bmat @ flux)[inner]

    H_MAX = 0.95

    def _propagate_hematocrit(self, Q, phase_sep, theta):
        E = self.edges.shape[0]
        src = torch.where(Q >= 0, self.edges[:, 0], self.edges[:, 1])
        dst = torch.where(Q >= 0, self.edges[:, 1], self.edges[:, 0])
        q = Q.abs()
        rbc = torch.zeros(E, dtype=torch.float64)
        done = torch.zeros(E, dtype=torch.bool)
        self._unresolved_nodes = set()
        node_in = {i: [] for i in range(self.n_nodes)}
        node_out = {i: [] for i in range(self.n_nodes)}
        for e in range(E):
            node_out[int(src[e])].append(e)
            node_in[int(dst[e])].append(e)
        for _ in range(E + 1):
            progressed = False
            for node in range(self.n_nodes):
                outs = [e for e in node_out[node] if not done[e]]
                if not outs:
                    continue
                if node in self.H_in and not node_in[node]:
                    for e in outs:
                        rbc[e] = self.H_in[node] * q[e]
                        done[e] = True
                    progressed = True
                    continue
                if not all(done[e] for e in node_in[node]):
                    continue
                if not node_in[node]:                                    # source without assigned hematocrit
                    for e in outs:
                        rbc[e] = 0.0
                        done[e] = True
                    self._unresolved_nodes.add(node)
                    progressed = True
                    continue
                inflow_rbc = sum(rbc[e] for e in node_in[node])
                inflow_q = sum(q[e] for e in node_in[node])
                if node in self.pb:
                    # v0.9.5: node with imposed pressure AND inflow and outflow edges. It exchanges
                    # blood with the outside: Q_ext = Σ Q_out - Σ Q_in. Before, it was treated as an internal
                    # node, the incoming cells were split over a different flow rate and the hematocrit
                    # could come out as 4000 with valid = True.
                    #   Q_ext > 0 (blood enters): brings the node's inlet hematocrit, H_in[node];
                    #   Q_ext < 0 (blood leaves): well-mixed extraction, the outflows keep H.
                    out_q = sum(q[e] for e in outs)
                    ext = out_q - inflow_q
                    if float(out_q.detach()) < 1e-30:
                        total = 0.0 * inflow_rbc
                    elif float(ext.detach()) > 0:
                        if node in self.H_in:
                            total = inflow_rbc + self.H_in[node] * ext
                        else:                                            # blood enters without a defined hematocrit
                            self._unresolved_nodes.add(node)
                            total = inflow_rbc * out_q / inflow_q.clamp(min=1e-30)
                    else:
                        total = inflow_rbc * out_q / inflow_q.clamp(min=1e-30)
                    for e in outs:
                        rbc[e] = total * q[e] / out_q.clamp(min=1e-30)
                        done[e] = True
                    progressed = True
                    continue
                H_f = inflow_rbc / inflow_q.clamp(min=1e-30)
                if len(outs) == 1:
                    rbc[outs[0]] = inflow_rbc
                elif len(outs) == 2:
                    a, b = outs
                    if float((q[a] + q[b]).detach()) < 1e-30:                       # two branches with no flow: no 0/0
                        rbc[a] = rbc[b] = 0.0
                        done[a] = done[b] = True
                        progressed = True
                        continue
                    FQ = q[a] / (q[a] + q[b])
                    D_f = torch.stack([self.D[e] for e in node_in[node]]).max()      # v0.9.5: no float()
                    Fa = phase_sep(FQ.view(1).float(), self.D[a].view(1).float(), self.D[b].view(1).float(),
                                   D_f.view(1).float(), H_f.view(1).float(), theta).double().squeeze()
                    # v0.9.3: the fraction is constrained so that NO daughter exceeds H_MAX. Before, H
                    # was clipped afterwards, and the returned red-cell flux no longer satisfied
                    # Q_rbc = H Q. The interval is nonempty whenever the inlet H ≤ H_MAX.
                    # (v0.9.4: the limits are tensors, without .detach(): the gradient with respect to flow rate and
                    # hematocrit is preserved when the constraint is active)
                    if float(inflow_rbc.detach()) > 0:
                        hi = torch.clamp(self.H_MAX * q[a] / inflow_rbc, max=1.0)
                        lo = torch.clamp(1.0 - self.H_MAX * q[b] / inflow_rbc, min=0.0)
                        if float((hi - lo).detach()) >= 0:
                            Fa = torch.minimum(torch.maximum(Fa, lo), hi)
                    rbc[a] = Fa * inflow_rbc
                    rbc[b] = (1 - Fa) * inflow_rbc                       # exact conservation
                else:                                                     # >2 outflows: split by flow
                    qsum = sum(q[k] for k in outs)
                    for e in outs:
                        rbc[e] = inflow_rbc * q[e] / qsum if float(qsum.detach()) > 1e-30 else 0.0 * inflow_rbc
                for e in outs:
                    done[e] = True
                progressed = True
            if bool(done.all()) or not progressed:
                break
        self._unresolved = int((~done).sum()) + len(self._unresolved_nodes)
        H = torch.where(q > 1e-30, rbc / q.clamp(min=1e-30), torch.zeros_like(q)).clamp(min=0.0)
        # v0.9.4: the PROPAGATED flux is returned (with the edge's sign), not a reconstructed H·Q; thus
        # rbc_identity = max |R_propagated - H Q| is an independent check and not an identity
        return H, rbc * torch.sign(Q + (Q == 0).double())
