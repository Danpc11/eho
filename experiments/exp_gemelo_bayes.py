"""La memoria bayesiana como sistema dentro de Gemelo (v0.10.4): predicción, abstención y centinela.

Una colmena entrenada (EHO_AGENTES agentes, 10 por defecto) y su memoria bayesiana de campos. Poblaciones de prueba de
exp_novedad.py: conocido, cambio visible en las entradas y cambio oculto (mismas entradas, otra física).

A. Predicción con k = 0, 2, 5 mediciones del paciente (escalares: MAE en la escala de la colmena; campos:
   RMSE entre la RMS de los campos de la población): base (media del ensamble),
   colmena con contexto (Gemelo.predecir), memoria bayesiana con solo escalares observados y con
   escalares y campos observados.
B. Abstención con k = k_contexto: el certificado LTT de la colmena (v0.9) frente al de la memoria con dos
   señales (incertidumbre de la posterior; más el desacuerdo entre agentes). Por población: cobertura,
   riesgo selectivo (fracción de aceptados que fallan la tolerancia) y tasa de fallo sin abstención.
   La garantía solo vale en la población de calibración (conocido); las demás miden qué pasa fuera.
C. Centinela, α = 0.1: centinela bayesiano frente al de la v0.8 (sorpresa ACh/NE), los dos con p-valor
   conformal por paciente. Falsas alarmas en lo conocido; potencia en los cambios.

    PYTHONPATH=. python3 experiments/exp_gemelo_bayes.py burgers1d 0 [epocas]
"""
import copy
import json
import os
import sys
import time

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "experiments")
from eho.procedencia import procedencia, directorio_resultados
RES = directorio_resultados()
from eho import Gemelo
from eho.dominios import concat
from eho.dominios.base import subset
from eho.centinela import Centinela
from exp_novedad import SETUP, build_sets

TASA = os.environ.get("EHO_TASA", "constante")
ETQ = "cos" if TASA == "coseno" else ""
ALPHA, KS = 0.1, (0, 2, 5)
N_AGENTES = int(os.environ.get("EHO_AGENTES", "10"))
N_CAL = int(os.environ.get("EHO_N_CAL", "400"))   # pacientes de calibración de los certificados (LTT)
N_CAL_CENTINELA = 300          # la garantía conformal es marginal: con 120 pacientes una sola calibración
                               # puede dar 0.05-0.16 de falsas alarmas con α = 0.1 (v0.10.4)
if os.environ.get("EHO_HILOS"):
    torch.set_num_threads(int(os.environ["EHO_HILOS"]))


def por_paciente(ds, k, seed):
    """Lista de (contexto, consulta): k mediciones al azar y una consulta por paciente."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        ids = ids[torch.randperm(ids.numel(), generator=g)]
        out.append((subset(ds, ids[:k]) if k else None, subset(ds, ids[k:k + 1])))
    return out


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    t0 = time.time()
    cfg = {"nombre": f"gemelo_bayes_{name}", "dominio": {**SETUP[name]["dominio"], "episodios_calibracion": N_CAL},
           # v0.10.4: la colmena también con certificado LTT (por defecto se calibra por cobertura, sin garantía)
           "colmena": {"n_agentes": N_AGENTES, "protocolos": [0, 2, 5], "calibracion": "ltt"},
           "entrenamiento": {"epocas": epochs, "semilla": seed, "tasa": TASA}}
    g = Gemelo.desde_config(cfg).entrenar(verbose=False)
    g.ajustar_memoria_bayesiana(r=4)
    known, visible, hidden = build_sets(g, name, seed, n_ep=40)
    pobl = {"conocido": known, "visible": visible, "oculto": hidden}
    kc = g.cfg.colmena.k_contexto
    res = {"dominio": name, "semilla": seed, "epocas": epochs, "k_contexto": kc, "agentes": N_AGENTES,
           "pacientes_calibracion_centinela": N_CAL_CENTINELA,
           "pacientes_calibracion_certificados": N_CAL}

    # ---------------------------------------------------------------- A. predicción
    A = {}
    for p, ds in pobl.items():
        A[p] = {}
        escala_campos = ds["fields"].float().pow(2).mean().sqrt().clamp(min=1e-8)
        for k in KS:
            acc = {m: [] for m in ("base", "colmena", "bayes_escalares", "bayes_campos")}
            accf = {m: [] for m in ("base", "colmena", "bayes_escalares", "bayes_campos")}
            for ctx, q in por_paciente(ds, k, 1000 * seed + k):
                y, f = q["scalars"].float(), q["fields"].float()
                rc = g.predecir(q, ctx)
                rs = g.predecir_bayes(q, ctx, usar_campos=False)
                rf = g.predecir_bayes(q, ctx, usar_campos=True)
                for m, (ps, pf) in {"base": (rf["base"], rf["base_campos"]), "colmena": (rc["escalares"], rc["campos"]),
                                    "bayes_escalares": (rs["escalares"], rs["campos"]),
                                    "bayes_campos": (rf["escalares"], rf["campos"])}.items():
                    acc[m].append(float(((ps - y).abs() / g.escala).mean()))
                    accf[m].append(float((pf - f).pow(2).mean().sqrt() / escala_campos))
            mean = lambda v: float(torch.tensor(v).mean())
            A[p][str(k)] = {"escalares_mae_escalado": {m: mean(v) for m, v in acc.items()},
                            "campos_rmse_relativo": {m: mean(v) for m, v in accf.items()}}
    res["A_prediccion"] = A

    # ---------------------------------------------------------------- B. abstención
    B = {}
    certs = {}
    for senal in ("bayes", "bayes+ensamble"):
        certs[senal] = g.calibrar_bayes(senal=senal, protocolos=[0, 2, 5])[kc]     # mismo reparto de δ que la colmena
        B_s = {}
        for p, ds in pobl.items():
            ok, falla = [], []
            cert = g.cert_bayes[kc]
            for ctx, q in por_paciente(ds, kc, 7 + seed):
                r = g.predecir_bayes(q, ctx)
                ok.append(bool(r["aceptado"][0])); falla.append(bool(cert.falla(r["escalares"], q["scalars"].float())[0]))
            ok, falla = torch.tensor(ok), torch.tensor(falla)
            B_s[p] = {"cobertura": float(ok.float().mean()),
                      "riesgo_selectivo": float(falla[ok].float().mean()) if ok.any() else float("nan"),
                      "fallo_sin_abstencion": float(falla.float().mean())}
        B[f"memoria_{senal}"] = B_s
    B_c = {}
    for p, ds in pobl.items():
        r = g.evaluar_colectivo(ds, k=kc)
        B_c[p] = {"cobertura": r["cobertura"], "riesgo_selectivo": r["riesgo_selectivo"]}
    B["colmena"] = B_c
    res["B_abstencion"] = B
    res["B_certificados"] = {**{f"memoria_{s}": c for s, c in certs.items()},
                             "colmena": getattr(g.predictores[kc], "ltt_info", None)}

    # ---------------------------------------------------------------- C. centinela
    regs, d0 = g.cfg.dominio.regimenes, g.dominio_variante(0)
    calib = concat(*[d0.generate(1, 8, regs[i % len(regs)], 43_000_000 + 1000 * seed + i) for i in range(N_CAL_CENTINELA)])
    g.calibrar_centinela_bayes(calib=calib, alpha=ALPHA)
    cen = Centinela(g.agentes, g.escala, k=None, alpha=ALPHA).fit(calib, seed=seed)
    C = {"centinela_bayes": {}, "centinela_v08": {}}
    for p, ds in pobl.items():
        est = g.vigilar_bayes(ds, semilla=seed)["estados"]
        C["centinela_bayes"][p] = sum(e == "fuera_de_dominio" for e in est) / len(est)
        C["centinela_v08"][p] = float(cen.patient_alarms(ds, seed=seed)[0].float().mean())
    res["C_tasa_alarma"] = C
    res["segundos"] = round(time.time() - t0, 1)
    res["procedencia"] = procedencia()
    out = f"{RES}/gemelo_bayes_{name}{ETQ}_s{seed}.json"
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{name} s{seed} ({res['segundos']} s) -> {out}")
    for p in pobl:
        print(f"A {p:9s} k=2 escalares", {m: round(v, 3) for m, v in A[p]["2"]["escalares_mae_escalado"].items()})
        print(f"A {p:9s} k=2 campos   ", {m: round(v, 3) for m, v in A[p]["2"]["campos_rmse_relativo"].items()})
    for m, d in B.items():
        print("B", m, {p: {k: round(v, 3) for k, v in x.items()} for p, x in d.items()})
    print("C", C)


if __name__ == "__main__":
    main()
