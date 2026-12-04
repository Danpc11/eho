"""Experiment A: data efficiency and ablations (mixed synthetic data).

Compares full EHO, no memory, no ecology (static MoE + load-balancing loss)
and a per-point MLP baseline, with 150 and 600 training samples.
"""
import json, sys, time
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from eho.data.synthetic import make_dataset, concat
from eho import default_device
from eho.model import EHO, sample_losses
from eho.train import fit, evaluate, batches, calibrate_memory
from eho.data.synthetic import subset


class PointMLP(nn.Module):
    """Baseline: per-point MLP + global MLP (no slicing, Hopfield or experts)."""

    def __init__(self, d_cond=7, d=96):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(3 + d_cond, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.s = nn.Sequential(nn.Linear(d_cond + 1, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, b, **kw):
        B, N, _ = b["points"].shape
        f = self.f(torch.cat([b["points"], b["cond"].unsqueeze(1).expand(B, N, -1)], -1))
        s = self.s(torch.cat([b["cond"], b["gdot"].log().unsqueeze(-1)], -1))
        return {"fields": f, "scalars": s}


def fit_mlp(m, tr, epochs, bs=32, lr=2e-3):
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        m.train()
        for b in batches(tr, bs):
            o = m(b)
            loss = sample_losses(o["fields"], o["scalars"], b).mean()
            opt.zero_grad(); loss.backward(); opt.step()


def data(n, seed):
    k = n // 3
    return concat(make_dataset(k, "healthy", seed=seed), make_dataset(k, "prediabetes", seed=seed + 1),
                  make_dataset(n - 2 * k, "t2d", seed=seed + 2))


if __name__ == "__main__":
    seeds = [0, 1, 2]
    epochs_for = {150: 60, 600: 25}          # roughly the same number of gradient steps
    test = data(600, 1000)
    val = data(150, 2000)
    results = []
    for n in [150, 600]:
      epochs = epochs_for[n]
      for seed in seeds:
        tr = data(n, 10 + n + 100 * seed)
        for name in ["EHO full", "no memory", "no ecology", "MLP base"]:
            torch.manual_seed(seed)
            t0 = time.time()
            if name == "MLP base":
                m = PointMLP(); fit_mlp(m, tr, epochs); log = {}  # the baseline runs on CPU
                species = None
            else:
                m = EHO(use_memory=(name != "no memory"), use_ecology=(name != "no ecology")).to(default_device())
                # 20 % of the training data is held out to calibrate the memory
                nc = n // 5
                fit_tr, calib = subset(tr, torch.arange(nc, n)), subset(tr, torch.arange(nc))
                if name == "no memory":
                    fit_tr = tr
                log = fit(m, fit_tr, val, epochs=epochs, verbose=False)
                log["calibration"] = calibrate_memory(m, calib, val)
                species = int(m.moe.active.sum())
            ev = evaluate(m, test)
            ev.update({"model": name, "n_train": n, "seed": seed, "seconds": round(time.time() - t0, 1),
                       "parameters": sum(p.numel() for p in m.parameters()), "species": species,
                       "invasions": log.get("invasions", []),
                       "calibration": log.get("calibration")})
            results.append(ev)
            print(json.dumps({k: v for k, v in ev.items() if k != "invasions"}, ensure_ascii=False), flush=True)
    json.dump(results, open("results/ablation.json", "w"), ensure_ascii=False, indent=1)
