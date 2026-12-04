"""Regla compuesta centinela + certificado (v0.10.4) con las tolerancias prerregistradas.

Pregunta: el certificado de la memoria no protege fuera de dominio (acepta casi todo con cambio oculto).
¿Lo arregla aceptar solo si el centinela del contexto no alarma, certificando el umbral con esa misma regla?

Una colmena entrenada (EHO_AGENTES, 10 por defecto) y su memoria bayesiana de campos. Tolerancias
absolutas, riesgo y δ de configs/preregistro.yaml. Población de prueba declarada en el prerregistro:
60 % conocidos, 20 % cambio visible, 20 % cambio oculto (48 + 16 + 16 pacientes, de exp_novedad.py).
Una consulta por paciente, k = 2 mediciones de contexto al azar.

Decisiones comparadas (todas con certificado LTT):
    colmena                 la de la v0.9 (riesgo y tolerancia prerregistrados)
    memoria                 incertidumbre de la posterior
    memoria+ensamble        más el desacuerdo entre agentes
    compuesta               centinela del contexto (α = 0.1) y memoria
    compuesta+ensamble      centinela del contexto y memoria+ensamble
    memoria+contexto        incertidumbre inflada por max(1, sorpresa del contexto) (razón de Birge)
    compuesta+contexto      centinela del contexto y memoria+contexto
Por población: cobertura, riesgo selectivo y fallo sin abstención. La garantía solo vale en "conocido".
También la tasa de fallo de la memoria sin abstención con otras tolerancias (0.125, 0.25 y 0.5 DE), para
ver si la elegida deja algo de qué abstenerse.

    PYTHONPATH=. python3 experiments/exp_regla_compuesta.py sangre 100 [epocas]
    EHO_PREDICTOR=fno PYTHONPATH=. python3 experiments/exp_regla_compuesta.py burgers1d 100   # otro predictor base
"""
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
from eho.preregistro import para_dominio
from exp_novedad import SETUP, build_sets

TASA = os.environ.get("EHO_TASA", "constante")
ETQ = "cos" if TASA == "coseno" else ""
N_AGENTES = int(os.environ.get("EHO_AGENTES", "10"))
PREDICTOR = os.environ.get("EHO_PREDICTOR", "eho")      # v0.10.4: predictor base (eho | fno | transolver | ...)
N_CAL, N_CAL_CEN, K = 400, 300, 2
# DE poblacional de cada salida (la que fija la tolerancia; ver configs/preregistro.yaml)
DE = {"sangre": [0.197, 0.062], "burgers1d": [0.693, 1.207], "edp1d": [0.177, 0.703]}
if os.environ.get("EHO_HILOS"):
    torch.set_num_threads(int(os.environ["EHO_HILOS"]))


def una_por_paciente(ds, k, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for e in ds["episode"].unique():
        ids = torch.nonzero(ds["episode"] == e).flatten()
        ids = ids[torch.randperm(ids.numel(), generator=g)]
        out.append((subset(ds, ids[:k]), subset(ds, ids[k:k + 1])))
    return out


def auroc(puntuacion, positivo):
    """P(puntuación de un fallo > la de un acierto), con empates a la mitad. NaN si falta una clase."""
    pos, neg = puntuacion[positivo], puntuacion[~positivo]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    d = pos.unsqueeze(1) - neg.unsqueeze(0)
    return float((d > 0).float().mean() + 0.5 * (d == 0).float().mean())


def primeros(ds, n):
    eps = ds["episode"].unique()[:n]
    return subset(ds, torch.nonzero(torch.isin(ds["episode"], eps)).flatten())


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    t0 = time.time()
    pre = para_dominio(name)
    cfg = {"nombre": f"compuesta_{name}", "dominio": {**SETUP[name]["dominio"], "episodios_calibracion": N_CAL},
           "colmena": {"n_agentes": N_AGENTES, "protocolos": [K], "calibracion": "ltt", "riesgo": pre["riesgo"],
                       "delta": pre["delta"], "tolerancia_absoluta": pre["tolerancia_absoluta"]},
           "modelo": {"predictor": PREDICTOR},
           "entrenamiento": {"epocas": epochs, "semilla": seed, "tasa": TASA}}
    g = Gemelo.desde_config(cfg).entrenar(verbose=False)
    g.ajustar_memoria_bayesiana(r=4)
    known, visible, hidden = build_sets(g, name, seed, n_ep=48)
    pobl = {"conocido": known, "visible": primeros(visible, 16), "oculto": primeros(hidden, 16)}
    regs, d0 = g.cfg.dominio.regimenes, g.dominio_variante(0)
    cal_cen = concat(*[d0.generate(1, 8, regs[i % len(regs)], 44_000_000 + 1000 * seed + i) for i in range(N_CAL_CEN)])
    tol = torch.tensor(pre["tolerancia_absoluta"])
    de = torch.tensor(DE[name])
    res = {"dominio": name, "semilla": seed, "epocas": epochs, "agentes": N_AGENTES, "k": K, "predictor": PREDICTOR,
           "tolerancia_absoluta": pre["tolerancia_absoluta"], "riesgo": pre["riesgo"], "delta": pre["delta"],
           "prerregistro_confirmado": pre["confirmado"], "huella_prerregistro": pre["huella"],
           "poblacion": {p: int(ds["episode"].unique().numel()) for p, ds in pobl.items()}}

    decisiones = {}
    for nombre, senal, comp in (("memoria", "bayes", False), ("memoria+ensamble", "bayes+ensamble", False),
                                ("compuesta", "bayes", True), ("compuesta+ensamble", "bayes+ensamble", True),
                                # v0.10.4: incertidumbre inflada por la sorpresa del contexto (razón de Birge)
                                ("memoria+contexto", "bayes+contexto", False),
                                ("compuesta+contexto", "bayes+contexto", True)):
        info = g.calibrar_bayes(protocolos=[K], senal=senal, compuesto=comp, alpha_centinela=0.1,
                                calib_centinela=cal_cen if comp else None)[K]
        ok, falla, errs, alarmas, apoyos = {}, {}, {}, {}, {}
        cert = g.cert_bayes[K]
        for p, ds in pobl.items():
            o, f, e, a, ap = [], [], [], [], []
            for ctx, q in una_por_paciente(ds, K, 7 + seed):
                r = g.predecir_bayes(q, ctx)
                err = ((r["escalares"] - q["scalars"].float()).abs())[0]
                o.append(bool(r["aceptado"][0])); f.append(bool((err / tol).mean() > 1)); e.append(err)
                pc = r.get("p_centinela_contexto")
                a.append(pc is not None and pc <= 0.1)
                ap.append(float(cert.apoyo(r["desviacion"], pc)[0]))
            ok[p], falla[p], errs[p], alarmas[p] = torch.tensor(o), torch.tensor(f), torch.stack(e), torch.tensor(a)
            apoyos[p] = torch.tensor(ap)
        decisiones[nombre] = {"certificado": info, "por_poblacion": {}}
        for p in pobl:
            decisiones[nombre]["por_poblacion"][p] = {
                "cobertura": float(ok[p].float().mean()),
                "riesgo_selectivo": float(falla[p][ok[p]].float().mean()) if ok[p].any() else float("nan"),
                "fallo_sin_abstencion": float(falla[p].float().mean()),
                "alarma_centinela": float(alarmas[p].float().mean()) if comp else None}
        # calidad de la señal, aparte de LTT: AUROC del apoyo (bajo = fallará) para separar fallos de aciertos
        for p in list(pobl) + ["mezcla"]:
            A_ = torch.cat(list(apoyos.values())) if p == "mezcla" else apoyos[p]
            F_ = torch.cat(list(falla.values())) if p == "mezcla" else falla[p]
            dest = decisiones[nombre].setdefault("auroc_fallo", {})
            dest[p] = auroc(-A_, F_)
        todos_ok, todos_f = torch.cat(list(ok.values())), torch.cat(list(falla.values()))
        decisiones[nombre]["mezcla"] = {"cobertura": float(todos_ok.float().mean()),
                                        "riesgo_selectivo": float(todos_f[todos_ok].float().mean()) if todos_ok.any() else float("nan"),
                                        "fallo_sin_abstencion": float(todos_f.float().mean())}
        if nombre == "memoria":           # ¿deja la tolerancia algo de qué abstenerse? (otros múltiplos de la DE)
            res["fallo_memoria_por_tolerancia"] = {
                p: {str(c): float(((errs[p] / (c * de)).mean(-1) > 1).float().mean()) for c in (0.125, 0.25, 0.5)}
                for p in pobl}
    # colmena (v0.9), mismo protocolo: una consulta por paciente con K de contexto
    col = {}
    for p, ds in pobl.items():
        o, f = [], []
        for ctx, q in una_por_paciente(ds, K, 7 + seed):
            r = g.predecir(q, ctx)
            o.append(bool(r["aceptado"][0]))
            f.append(bool(((r["escalares"] - q["scalars"].float()).abs()[0] / tol).mean() > 1))
        o, f = torch.tensor(o), torch.tensor(f)
        col[p] = {"cobertura": float(o.float().mean()),
                  "riesgo_selectivo": float(f[o].float().mean()) if o.any() else float("nan"),
                  "fallo_sin_abstencion": float(f.float().mean())}
    decisiones["colmena"] = {"certificado": getattr(g.predictores[K], "ltt_info", None), "por_poblacion": col}
    res["decisiones"] = decisiones
    res["segundos"] = round(time.time() - t0, 1)
    res["procedencia"] = procedencia()
    suf = "" if PREDICTOR == "eho" else f"_{PREDICTOR}"
    out = f"{RES}/compuesta_{name}{ETQ}{suf}_s{seed}.json"
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{name} s{seed} ({res['segundos']} s) -> {out}")
    print("fallo de la memoria según tolerancia (múltiplo de la DE):", res["fallo_memoria_por_tolerancia"])
    for n, d in decisiones.items():
        print(n, {p: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for p, x in d["por_poblacion"].items()},
              "certificado:", (d["certificado"] or {}).get("certificado"))


if __name__ == "__main__":
    main()
