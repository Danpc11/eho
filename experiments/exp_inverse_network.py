"""Experiments C and D.

C: microvascular network with the viscosity learned by the EHO (healthy vs T2D).
D: inverse inference by flow matching using the EHO as a fast simulator,
   evaluated on observations from the "true" (synthetic) simulator.
"""
import json, sys, math
import torch

sys.path.insert(0, ".")
from eho.data.synthetic import (make_dataset, concat, sample_theta, ground_truth,
                                make_condition_vector, THETA_NAMES)
from eho import default_device
from eho.model import EHO
from eho.train import fit
from eho.network import PhaseSeparation
from eho.inference import FlowMatchingPosterior
from tests.test_guarantees import binary_tree

# Measurement conditions (H, D [μm], γ̇ [1/s]) that make up the observed vector x
OBS = [(0.45, 50.0, 1.0), (0.45, 50.0, 10.0), (0.45, 50.0, 200.0),
       (0.35, 10.0, 50.0), (0.45, 8.0, 50.0), (0.45, 25.0, 50.0)]


def eho_observables(model, theta, n_points=64):
    """x = [log η_app at the 6 conditions, δ/R at 2 of them] using the EHO."""
    xs = []
    B = theta.shape[0]
    with torch.no_grad():
        for H, D, g in OBS:
            Ht, Dt, gt = torch.full((B,), H), torch.full((B,), D), torch.full((B,), g)
            pts, _, _ = ground_truth(theta, Ht, Dt, gt, n_points)          # geometry only
            b = {"points": pts, "cond": make_condition_vector(theta, Ht, Dt, gt), "gdot": gt}
            xs.append(model(b)["scalars"].cpu())
    x = torch.stack(xs, 1)                                                 # [B,6,2]
    return torch.cat([x[:, :, 0], x[:, 3:5, 1]], -1)


def true_observables(theta, noise=0.02):
    xs = []
    B = theta.shape[0]
    for H, D, g in OBS:
        _, _, s = ground_truth(theta, torch.full((B,), H), torch.full((B,), D), torch.full((B,), g), 8)
        xs.append(s)
    x = torch.stack(xs, 1)
    x = torch.cat([x[:, :, 0], x[:, 3:5, 1]], -1)
    return x + noise * torch.randn_like(x)


def mixed_prior(n):
    k = n // 3
    return torch.cat([sample_theta(k, "healthy"), sample_theta(k, "prediabetes"), sample_theta(n - 2 * k, "t2d")])


if __name__ == "__main__":
    torch.manual_seed(0)
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    INFLATE = "--discrepancy" in sys.argv
    tr = concat(make_dataset(300, "healthy", seed=1), make_dataset(300, "prediabetes", seed=2), make_dataset(300, "t2d", seed=3))
    va = concat(make_dataset(60, "healthy", seed=4), make_dataset(60, "t2d", seed=5))
    model = EHO().to(default_device())
    fit(model, tr, va, epochs=epochs, verbose=False)
    model.eval()
    res = {}

    # ---------- C: microvascular network ----------
    def viscosity_from_eho(theta, gdot=100.0):
        def fn(D, H):
            E = D.shape[0]
            th = theta.expand(E, -1)
            g = torch.full((E,), gdot)
            pts, _, _ = ground_truth(th, H.float(), D.float(), g, 64)
            b = {"points": pts, "cond": make_condition_vector(th, H.float(), D.float(), g), "gdot": g}
            with torch.no_grad():
                return model(b)["scalars"][:, 0].exp().double().cpu()
        return fn

    net_res = {}
    for name, th in [("healthy", torch.tensor([[0.2, 0.2, 0.2, 0.3]])), ("t2d", torch.tensor([[0.8, 0.8, 0.6, 0.6]]))]:
        net = binary_tree(levels=4)
        r = net.solve(viscosity_from_eho(th), PhaseSeparation())
        if not r["valid"]:                                     # v0.9.5: do not use physically invalid solutions
            raise RuntimeError(f"Invalid microvascular solution ({name}): {r['checks']}")
        Q = r["Q"].abs()
        terminal = Q[-16:]                                                  # 16 terminal branches
        net_res[name] = {"total_flow": float(Q[0]), "CV_perfusion_terminal": float(terminal.std() / terminal.mean()),
                         "H_terminal_min": float(r["H"][-16:].detach().min()), "H_terminal_max": float(r["H"][-16:].detach().max()),
                         "max_mass_residual": float(r["mass_residual"].abs().max()),
                         "max_cell_residual": float(r["rbc_residual"].abs().max()),
                         "valid": r["valid"], "iterations": r["iterations"],
                         "constitutive_residual": r["constitutive_residual"], "H_max": r["H_max"]}
    net_res["flow_drop_t2d_vs_healthy_%"] = 100 * (1 - net_res["t2d"]["total_flow"] / net_res["healthy"]["total_flow"])
    res["network"] = net_res
    print(json.dumps(net_res, indent=1), flush=True)

    # ---------- D: inverse inference ----------
    # Model discrepancy: EHO error vs the true simulator on validation.
    th_cal = mixed_prior(500)
    disc = (true_observables(th_cal, noise=0.0) - eho_observables(model, th_cal))
    disc_sd = disc.std(0)
    noise_sd = torch.sqrt(0.02 ** 2 + (disc_sd ** 2 if INFLATE else 0.0))
    res.setdefault("meta_inverse", {})["discrepancy_sd"] = disc_sd.tolist()
    th_train = mixed_prior(6000)
    x_train = torch.cat([eho_observables(model, th_train[i:i + 500]) for i in range(0, 6000, 500)])
    if INFLATE:
        # mean bias of the discrepancy (Kennedy-O'Hagan-type correction, zeroth order)
        x_train = x_train + disc.mean(0)
        res["meta_inverse"]["mean_discrepancy"] = disc.mean(0).tolist()
    x_train = x_train + noise_sd * torch.randn_like(x_train)
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    th_logit = torch.logit(th_train.clamp(1e-3, 1 - 1e-3))
    fm = FlowMatchingPosterior(4, x_train.shape[1])
    opt = torch.optim.Adam(fm.parameters(), lr=1e-3)
    for it in range(4000):
        idx = torch.randint(0, 6000, (256,))
        loss = fm.loss(th_logit[idx], (x_train[idx] - mu) / sd)
        opt.zero_grad(); loss.backward(); opt.step()
    th_test = mixed_prior(150)
    x_test = (true_observables(th_test) - mu) / sd                           # "real" data
    cover, err, width = torch.zeros(4), torch.zeros(4), torch.zeros(4)
    for i in range(150):
        s = torch.sigmoid(fm.sample(x_test[i], 300))
        lo, hi = s.quantile(0.05, 0), s.quantile(0.95, 0)
        cover += ((th_test[i] >= lo) & (th_test[i] <= hi)).float()
        err += (s.median(0).values - th_test[i]).abs()
        width += hi - lo
    prior_width = (mixed_prior(20000).quantile(0.95, 0) - mixed_prior(20000).quantile(0.05, 0))
    inv = {n: {"coverage_90%": float(cover[k] / 150), "median_error": float(err[k] / 150),
               "interval_width": float(width[k] / 150), "prior_width": float(prior_width[k])}
           for k, n in enumerate(THETA_NAMES)}
    res["inverse_with_discrepancy" if INFLATE else "inverse"] = inv
    print(json.dumps(inv, indent=1), flush=True)
    json.dump(res, open("results/inverse_network%s.json" % ("_discrepancy" if INFLATE else ""), "w"),
              ensure_ascii=False, indent=1)
