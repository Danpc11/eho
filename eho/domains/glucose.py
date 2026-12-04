"""Glucose domain (v0.12): the response of a patient's blood glucose to a meal.

Simulator: the meal model of the glucose-insulin system of Dalla Man, Rizza and Cobelli (IEEE Trans Biomed
Eng 54(10):1740-1749, 2007), the core of the UVA/Padova simulator. Equations and the two published parameter
sets (normal subject and type 2 diabetes) as in BioModels BIOMD0000000379 and in the MathWorks SimBiology
"insulindemo" model. Two simplifications, stated: hepatic insulin extraction is held at its basal value
(HE = HE_b), and the basal state is computed analytically, so each patient starts at its own steady state.

Each episode is a PATIENT with hidden physiology θ (insulin sensitivity, beta-cell response, gastric
emptying, absorption, hepatic glucose production...); its samples are MEALS that differ in carbohydrate
content and in how fast they are emptied and absorbed (fat, fiber and protein slow a meal down). This is
what continuous glucose monitoring (CGM) records in the clinic: a patient's glucose curve after each meal.

Visible conditions: carbohydrates [g] and speed of the meal (of the sample); fasting glucose [mg/dL] and
body weight [kg] (of the patient, measured in any visit).
Outputs:
    scalars   glucose 2 h after the meal [mmol/L] (the clinical postprandial criterion) and the incremental
              area under the curve over 0-2 h [mmol/L x h] (the standard measure of a meal's glycemic response)
    field     the glucose curve from 0 to 4 h every 5 min (what a CGM gives)
Regimes:
    healthy, prediabetes, t2d   normal and T2D parameter sets of the paper; prediabetes is their
                                geometric mean. Each patient varies around its set (log-normal).
    insulin_deficient           HIDDEN shift: T2D with failing beta cells (secretion at 20 %); same inputs,
                                different physiology (e.g. latent autoimmune diabetes taken for T2D).
VISIBLE shift: very large meals (carb_range = (150, 250) g).
"""
import math

import torch

from .base import Domain, register_domain

MG_PER_MMOL = 18.016

# Dalla Man et al. 2007, Table 1 (normal) and the type 2 diabetes column. Units: min, mg/kg, pmol/kg, dl/kg.
NORMAL = dict(VG=1.88, k1=0.065, k2=0.079, VI=0.05, m1=0.190, m2=0.484, m4=0.194, HEb=0.6,
              kmax=0.0558, kmin=0.0080, kabs=0.057, kgri=0.0558, f=0.90, b=0.82, d=0.010,
              kp2=0.0021, kp3=0.009, kp4=0.0618, ki=0.0079, Fcns=1.0, Vm0=2.50, Vmx=0.047, Km0=225.59,
              p2U=0.0331, K=2.30, alpha=0.050, beta=0.11, gamma=0.5, ke1=0.0005, ke2=339.0, Gb=91.76, Ib=25.49)
T2D = dict(VG=1.49, k1=0.042, k2=0.071, VI=0.04, m1=0.379, m2=0.673, m4=0.269, HEb=0.6,
           kmax=0.0465, kmin=0.0076, kabs=0.023, kgri=0.0465, f=0.90, b=0.68, d=0.09,
           kp2=0.0007, kp3=0.005, kp4=0.0786, ki=0.0066, Fcns=1.0, Vm0=4.65, Vmx=0.034, Km0=466.21,
           p2U=0.084, K=0.99, alpha=0.013, beta=0.05, gamma=0.5, ke1=0.0007, ke2=269.0, Gb=164.18, Ib=54.81)
# between-patient variability (coefficient of variation of a log-normal factor); the rest stay at the set value
CV = dict(kabs=0.25, kmax=0.20, Vmx=0.30, Km0=0.15, kp2=0.25, kp3=0.25, p2U=0.25, K=0.30, alpha=0.25,
          beta=0.30, Vm0=0.15, Gb=0.10, Ib=0.25)
REGIMES = ("healthy", "prediabetes", "t2d", "insulin_deficient")


def regime_parameters(regime: str) -> dict:
    if regime == "healthy":
        return dict(NORMAL)
    if regime in ("t2d", "insulin_deficient"):
        p = dict(T2D)
        if regime == "insulin_deficient":
            p["K"], p["beta"] = 0.2 * p["K"], 0.2 * p["beta"]
        return p
    if regime == "prediabetes":
        return {k: math.sqrt(NORMAL[k] * T2D[k]) for k in NORMAL}
    raise KeyError(f"unknown glucose regime '{regime}'; available: {REGIMES}")


def sample_patients(n: int, regime: str, generator=None) -> dict:
    """Parameters of n patients [n] each, around the regime's set."""
    base = regime_parameters(regime)
    p = {k: torch.full((n,), float(v), dtype=torch.float64) for k, v in base.items()}
    for k, cv in CV.items():
        s = math.sqrt(math.log(1 + cv ** 2))
        p[k] = p[k] * torch.exp(s * torch.randn(n, generator=generator, dtype=torch.float64) - s * s / 2)
    p["kgri"] = p["kmax"].clone()                    # as in the paper: k_gri = k_max
    p["BW"] = (78.0 + 12.0 * torch.randn(n, generator=generator, dtype=torch.float64)).clamp(50.0, 130.0)
    return p


def basal_state(p: dict) -> dict:
    """Steady state without a meal (X = 0, Y = 0) and the k_p1 that makes it a steady state."""
    Gpb = p["Gb"] * p["VG"]
    a, bq, c = p["k2"], p["k2"] * p["Km0"] + p["Vm0"] - p["k1"] * Gpb, -p["k1"] * Gpb * p["Km0"]
    Gtb = (-bq + torch.sqrt(bq * bq - 4 * a * c)) / (2 * a)
    Eb = p["ke1"] * (Gpb - p["ke2"]).clamp(min=0.0)
    EGPb = p["Fcns"] + Eb + p["k1"] * Gpb - p["k2"] * Gtb
    m3 = p["HEb"] * p["m1"] / (1 - p["HEb"])
    Ipb = p["Ib"] * p["VI"]
    Ilb = Ipb * (p["m2"] + p["m4"]) / p["m1"]
    Sb = (p["m1"] + m3) * Ilb - p["m2"] * Ipb
    Ipob = Sb / p["gamma"]
    kp1 = EGPb + p["kp2"] * Gpb + p["kp3"] * p["Ib"] + p["kp4"] * Ipob
    return dict(Gp=Gpb, Gt=Gtb, Il=Ilb, Ip=Ipb, I1=p["Ib"].clone(), Id=p["Ib"].clone(), X=torch.zeros_like(Gpb),
                Ipo=Ipob, Y=torch.zeros_like(Gpb), Qsto1=torch.zeros_like(Gpb), Qsto2=torch.zeros_like(Gpb),
                Qgut=torch.zeros_like(Gpb)), dict(m3=m3, Sb=Sb, kp1=kp1)


def simulate_meal(p: dict, carbs_g: torch.Tensor, speed: torch.Tensor, t_end: float = 240.0, dt: float = 0.5,
                  every: float = 5.0) -> torch.Tensor:
    """Plasma glucose [mg/dL] at t = 0, every, ..., t_end min after a meal of carbs_g grams eaten at t = 0.
    speed multiplies gastric emptying (k_max, k_min, k_gri) and intestinal absorption (k_abs). RK4, batched."""
    x, c = basal_state(p)
    D = carbs_g.to(torch.float64) * 1000.0                    # mg
    x["Qsto1"] = D.clone()
    sp = speed.to(torch.float64)
    kmax, kmin, kgri, kabs = p["kmax"] * sp, p["kmin"] * sp, p["kgri"] * sp, p["kabs"] * sp
    ae = 5.0 / (2.0 * D * (1 - p["b"]))
    be = 5.0 / (2.0 * D * p["d"])
    keys = list(x)

    def rhs(s):
        G, I = s["Gp"] / p["VG"], s["Ip"] / p["VI"]
        Qsto = s["Qsto1"] + s["Qsto2"]
        kempt = kmin + (kmax - kmin) / 2 * (torch.tanh(ae * (Qsto - p["b"] * D)) - torch.tanh(be * (Qsto - p["d"] * D)) + 2)
        Ra = p["f"] * kabs * s["Qgut"] / p["BW"]
        EGP = (c["kp1"] - p["kp2"] * s["Gp"] - p["kp3"] * s["Id"] - p["kp4"] * s["Ipo"]).clamp(min=0.0)
        Uid = (p["Vm0"] + p["Vmx"] * s["X"]) * s["Gt"] / (p["Km0"] + s["Gt"])
        E = p["ke1"] * (s["Gp"] - p["ke2"]).clamp(min=0.0)
        dGp = EGP + Ra - p["Fcns"] - E - p["k1"] * s["Gp"] + p["k2"] * s["Gt"]
        dG = dGp / p["VG"]
        thr = p["beta"] * (G - p["Gb"])
        dY = torch.where(thr >= -c["Sb"], -p["alpha"] * (s["Y"] - thr), -p["alpha"] * s["Y"] - p["alpha"] * c["Sb"])
        Spo = (s["Y"] + p["K"] * dG.clamp(min=0.0) + c["Sb"]).clamp(min=0.0)
        S = p["gamma"] * s["Ipo"]
        return dict(
            Gp=dGp, Gt=-Uid + p["k1"] * s["Gp"] - p["k2"] * s["Gt"],
            Il=-(p["m1"] + c["m3"]) * s["Il"] + p["m2"] * s["Ip"] + S,
            Ip=-(p["m2"] + p["m4"]) * s["Ip"] + p["m1"] * s["Il"],
            I1=-p["ki"] * (s["I1"] - I), Id=-p["ki"] * (s["Id"] - s["I1"]),
            X=-p["p2U"] * s["X"] + p["p2U"] * (I - p["Ib"]),
            Ipo=-p["gamma"] * s["Ipo"] + Spo, Y=dY,
            Qsto1=-kgri * s["Qsto1"], Qsto2=-kempt * s["Qsto2"] + kgri * s["Qsto1"],
            Qgut=-kabs * s["Qgut"] + kempt * s["Qsto2"])

    out = [x["Gp"] / p["VG"]]
    n_steps, per = int(round(t_end / dt)), int(round(every / dt))
    for i in range(1, n_steps + 1):
        k1 = rhs(x)
        k2 = rhs({k: x[k] + 0.5 * dt * k1[k] for k in keys})
        k3 = rhs({k: x[k] + 0.5 * dt * k2[k] for k in keys})
        k4 = rhs({k: x[k] + dt * k3[k] for k in keys})
        x = {k: x[k] + dt / 6 * (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k]) for k in keys}
        if i % per == 0:
            out.append(x["Gp"] / p["VG"])
    return torch.stack(out, -1)


@register_domain("glucose")
class Glucose(Domain):
    name = "glucose"
    d_point = 2
    d_cond = 4
    n_fields = 1
    n_scalars = 2
    regular_mesh = True          # uniform time grid in order (not periodic: spectral operators see a jump)
    expert = "generic"
    regimes = ["healthy", "t2d"]

    def __init__(self, carb_range=(20.0, 120.0), speed_range=(0.6, 1.4), t_end: float = 240.0, every: float = 5.0):
        """carb_range: carbohydrates per meal [g]; (150, 250) is the visible shift (very large meals).
        speed_range: factor on gastric emptying and absorption (slow meals < 1 < fast meals)."""
        self.carb_range, self.speed_range, self.t_end, self.every = tuple(carb_range), tuple(speed_range), t_end, every
        self.n_points = int(round(t_end / every)) + 1

    def generate(self, n_episodes, per_episode, regime, seed=0):
        g = torch.Generator().manual_seed(seed)
        pat = sample_patients(n_episodes, regime, g)
        n = n_episodes * per_episode
        p = {k: v.repeat_interleave(per_episode) for k, v in pat.items()}
        c0, c1 = self.carb_range
        carbs = c0 + (c1 - c0) * torch.rand(n, generator=g, dtype=torch.float64)
        s0, s1 = self.speed_range
        speed = s0 + (s1 - s0) * torch.rand(n, generator=g, dtype=torch.float64)
        G = simulate_meal(p, carbs, speed, self.t_end, 0.5, self.every) / MG_PER_MMOL      # [n, T] mmol/L
        t = torch.arange(self.n_points, dtype=torch.float64) * self.every
        i2h = int(round(120.0 / self.every))
        inc = (G[:, : i2h + 1] - G[:, :1]).clamp(min=0.0)                 # incremental, above the pre-meal value
        iauc = (inc[:, 1:] + inc[:, :-1]).sum(-1) * 0.5 * self.every / 60.0   # trapezoid, mmol/L x h
        scalars = torch.stack([G[:, i2h], iauc], -1).float()
        tn = (t / self.t_end).float().expand(n, -1)
        meal = torch.exp(-t / 30.0).float().unsqueeze(0) * ((carbs.float() - 70.0) / 30.0).unsqueeze(-1)
        pts = torch.stack([tn, meal], -1)                         # tokens: time and the meal's (decaying) load
        cond = torch.stack([(carbs - 70.0) / 30.0, (speed - 1.0) / 0.25, (p["Gb"] - 125.0) / 35.0,
                            (p["BW"] - 78.0) / 12.0], -1).float()
        return {"points": pts, "cond": cond, "fields": G.float().unsqueeze(-1), "scalars": scalars,
                "episode": torch.arange(n_episodes).repeat_interleave(per_episode),
                "carbs": carbs.float(), "speed": speed.float()}

    def postprocess(self, scalars):
        return scalars.clamp(min=0.0)
