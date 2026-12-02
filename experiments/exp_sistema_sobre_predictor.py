"""¿El sistema depende del núcleo? Memoria bayesiana y abstención montadas sobre varios predictores (v0.10.3).

Sobre cada predictor base (EHO, EHO sin núcleo, FNO, Transolver, DeepONet), entrenado igual que en
exp_lineas_base.py (mismos datos, semillas y particiones), se ajusta la memoria bayesiana de escalares y
campos (eho/memoria_bayes.py) SIN tocar el predictor, y se mide en pacientes de un régimen no visto:

  A. Adaptación sin gradiente con k = 0, 2 y 5 mediciones: error de escalares y de campos, y cobertura del
     intervalo del 95 %. Referencias con el mismo predictor: su adaptación propia (lectura de memoria en
     el EHO; ajuste fino afinado en los demás).
  B. Abstención con k = 2: ¿la desviación predictiva ordena los fallos? AUROC de fallo y riesgo al aceptar
     la mitad más segura. Fallo: error escalar medio, en unidades de la tolerancia del prerregistro, > 1.
     No se calcula el certificado (hace falta un conjunto de calibración aparte).

    PYTHONPATH=. python3 experiments/exp_sistema_sobre_predictor.py burgers1d 0 [epocas]
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, ".")
from eho.procedencia import procedencia, directorio_resultados
RES = directorio_resultados()
from eho.dominios import crear_dominio, concat
from eho.dominios.base import split_episodes, subset
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot
from eho.baselines import tuned_finetune, auroc
from eho.operadores import crear_operador, fit_operador
from eho.memoria_bayes import fit_memoria_bayes_campos, predecir_bayes_campos
from eho.preregistro import para_dominio

SETUP = {
    "sangre": dict(train=["sano", "dt2"], test="prediabetes"),
    "edp1d": dict(train=["difusivo", "advectivo"], test="mixto"),
    "burgers1d": dict(train=["viscoso", "poco_viscoso"], test="intermedio"),
}
KS = (0, 2, 5)
TASA = os.environ.get("EHO_TASA", "constante")
ETQ = "cos" if TASA == "coseno" else ""
BASES = ("eho", "eho_sin_nucleo", "fno", "transolver", "deeponet")
REJILLA = [dict(steps=st, lr=lr, mode="todo") for st in (10, 30) for lr in (1e-3, 3e-3)]


def errores(pred_s, pred_f, q):
    rel = torch.linalg.vector_norm(pred_f - q["fields"], dim=(1, 2)) / \
        torch.linalg.vector_norm(q["fields"], dim=(1, 2)).clamp(min=1e-6)
    return (pred_s - q["scalars"]).abs(), rel


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    s = SETUP[name]
    t0 = time.time()
    dom = crear_dominio(name)
    tr = concat(*[dom.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(s["train"])])
    va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(s["train"])])
    va_t = dom.generate(8, 12, s["test"], 1000 * seed + 70)
    te = dom.generate(20, 12, s["test"], 1000 * seed + 90)
    dv = int(dom.memory_values({k: v[:2] for k, v in tr.items()}).shape[-1])
    tol = torch.tensor(para_dominio(name)["tolerancia_absoluta"], dtype=torch.float32)
    res = {"dominio": name, "semilla": seed, "epocas": epochs, "tasa": TASA, "tolerancia": tol.tolist(), "bases": {}}
    for base in BASES:
        torch.manual_seed(seed)
        try:
            if base.startswith("eho"):
                m = EHOCentral(dom, memory="completa", d_val=dv, core="hopfield" if base == "eho" else "ninguno")
                fit_central(m, tr, va, epochs=epochs, schedule=TASA)
            else:
                m = crear_operador(base, dom, ejemplo=tr)
                fit_operador(m, tr, epochs=epochs, schedule=TASA)
        except ValueError as e:
            res["bases"][base] = {"no_aplica": str(e)}
            print(base, "no aplica", flush=True)
            continue
        m.eval()
        t = time.perf_counter()
        mb = fit_memoria_bayes_campos([m], tr, r=4, steps=400, seed=seed)
        fila = {"segundos_ajuste_memoria": round(time.perf_counter() - t, 1), "temperatura_campos": float(mb.temp.detach()),
                "bayes": {}, "propia": {}}
        for k in KS:
            ctx_idx, qry_idx = split_episodes(te, k, seed)
            S, F, cob, sd_all, err_all = [], [], [], [], []
            t = time.perf_counter()
            for e in te["episode"].unique():
                q = subset(te, qry_idx[te["episode"][qry_idx] == e])
                c = subset(te, ctx_idx[te["episode"][ctx_idx] == e]) if k else None
                r = predecir_bayes_campos(mb, [m], q, c)
                es, ef = errores(r["escalares"], r["campos"], q)
                S.append(es.mean(-1)); F.append(ef)
                cob.append((es <= 1.96 * r["desviacion"]).float().mean(-1))
                sd_all.append((r["desviacion"] / tol).mean(-1)); err_all.append((es / tol).mean(-1))
            seg = (time.perf_counter() - t) / te["episode"].unique().numel()
            S, F, cob = torch.cat(S), torch.cat(F), torch.cat(cob)
            fila["bayes"][f"k={k}"] = {"escalares_MAE": float(S.mean()), "campos_L2rel": float(F.mean()),
                                       "cobertura_95": float(cob.mean()), "segundos_por_paciente": seg}
            if k == 2:                                                    # B. abstención
                sd, falla = torch.cat(sd_all), torch.cat(err_all) > 1
                orden = sd.argsort()
                mitad = orden[: sd.numel() // 2]
                fila["abstencion_k=2"] = {
                    "tasa_fallo": float(falla.float().mean()),
                    "auroc_fallo": auroc(sd[~falla], sd[falla]) if falla.any() and (~falla).any() else float("nan"),
                    "fallo_en_mitad_mas_segura": float(falla[mitad].float().mean())}
            if base.startswith("eho"):
                fila["propia"][f"k={k}"] = evaluate_fewshot(m, te, k, seed)
            elif k:
                fila["propia"][f"k={k}"] = tuned_finetune(None, m, va_t, te, k, grid=REJILLA, seed=seed)
            else:
                fila["propia"][f"k={k}"] = evaluate_fewshot(m, te, 0, seed)
        fila["adaptacion_propia"] = "memoria del EHO" if base.startswith("eho") else "ajuste fino afinado"
        res["bases"][base] = fila
        print(base, json.dumps({a: {kk: (round(v["escalares_MAE"], 4), round(v["campos_L2rel"], 4)) for kk, v in fila[a].items()}
                                for a in ("bayes", "propia")}), fila["abstencion_k=2"], round(fila["temperatura_campos"], 3), flush=True)
    res["segundos"] = round(time.time() - t0, 1)
    res["procedencia"] = procedencia()
    json.dump(res, open(f"{RES}/sistema_{name}{ETQ}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("listo", res["segundos"], "s")


if __name__ == "__main__":
    main()
