"""Minimal example: trains the EHO on synthetic data, calibrates the memory and predicts.

    PYTHONPATH=. python3 quickstart.py
"""
import torch
from eho.data.synthetic import make_dataset, concat, subset
from eho import default_device
from eho.model import EHO
from eho.train import fit, evaluate, calibrate_memory

torch.manual_seed(0)
data = concat(make_dataset(200, "healthy", seed=1), make_dataset(200, "prediabetes", seed=2),
               make_dataset(200, "t2d", seed=3))
calib, train_set = subset(data, torch.arange(120)), subset(data, torch.arange(120, 600))
val = concat(make_dataset(50, "healthy", seed=4), make_dataset(50, "t2d", seed=5))
test = concat(make_dataset(150, "healthy", seed=6), make_dataset(150, "t2d", seed=7))

model = EHO().to(default_device())
log = fit(model, train_set, val, epochs=25)
print("memory calibration (improvement, (β, gate)):", calibrate_memory(model, calib, val))
print("test:", evaluate(model, test))
print("active species:", int(model.moe.active.sum()), "| abundances:", model.moe.n[model.moe.active].tolist())
print("invasions:", log.get("invasions"))

# Prediction for a hypothetical patient with rigid, aggregated blood, 8 μm tube
p = make_dataset(1, "t2d", seed=99)
out = model.eval()(p)
print("device:", model.device)
print("predicted apparent η_rel:", float(out["scalars"][0, 0].exp().detach()), "| true:", float(p["scalars"][0, 0].exp()))
