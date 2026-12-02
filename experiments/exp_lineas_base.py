"""Líneas base de operador y ablación del núcleo de Hopfield (v0.10.2).

Mismos datos, particiones, épocas, optimizador y pérdida para todos (los de exp_pocos_ejemplos.py):
se entrena con dos regímenes y se prueba en uno intermedio que no se vio.

    EHO                          núcleo de Hopfield, memoria completa
    EHO, núcleo de atención      lo mismo con un transformador convencional en lugar del núcleo de Hopfield
    EHO, atención compartida     el mismo bloque de atención en todos los pasos (recurrente, como Hopfield)
    EHO, sin núcleo              los estados rebanados no interactúan
    EHO, sin memoria             adaptación solo por ajuste fino
    Transolver, FNO, DeepONet, MLP por punto      implementaciones compactas propias (eho/operadores.py)

Con k = 0 nadie ve mediciones del paciente. Con k = 2 y 5, los modelos con memoria leen el contexto (sin
gradiente) y los demás se ajustan por paciente con hiperparámetros elegidos en validación.

    PYTHONPATH=. python3 experiments/exp_lineas_base.py burgers1d 0 [epocas]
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
from eho.central import EHOCentral
from eho.train_central import fit_central, evaluate_fewshot
from eho.baselines import tuned_finetune
from eho.operadores import OPERADORES, crear_operador, fit_operador, n_parametros

SETUP = {
    "sangre": dict(train=["sano", "dt2"], test="prediabetes"),
    "edp1d": dict(train=["difusivo", "advectivo"], test="mixto"),
    "burgers1d": dict(train=["viscoso", "poco_viscoso"], test="intermedio"),
}
KS = (2, 5)
TASA = os.environ.get("EHO_TASA", "constante")
ETQ = "cos" if TASA == "coseno" else ""
NUCLEOS = {"eho": "hopfield", "eho_nucleo_atencion": "atencion", "eho_atencion_compartida": "atencion_compartida",
           "eho_sin_nucleo": "ninguno"}
REJILLA = [dict(steps=st, lr=lr, mode="todo") for st in (10, 30) for lr in (1e-3, 3e-3)]


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    s = SETUP[name]
    t0 = time.time()
    dom = crear_dominio(name)
    tr = concat(*[dom.generate(40, 8, r, 1000 * seed + i) for i, r in enumerate(s["train"])])
    va = concat(*[dom.generate(6, 8, r, 1000 * seed + 50 + i) for i, r in enumerate(s["train"])])
    va_t = dom.generate(8, 12, s["test"], 1000 * seed + 70)            # validación del ajuste fino
    te = dom.generate(20, 12, s["test"], 1000 * seed + 90)
    dv = int(dom.memory_values({k: v[:2] for k, v in tr.items()}).shape[-1])
    res = {"dominio": name, "semilla": seed, "epocas": epochs, "tasa": TASA, "modelos": {}}

    def anota(etq, fila):
        res["modelos"][etq] = fila
        print(etq, json.dumps({k: (round(v["escalares_MAE"], 4), round(v["campos_L2rel"], 4)) if isinstance(v, dict)
                               and "escalares_MAE" in v else v for k, v in fila.items()}, ensure_ascii=False), flush=True)

    for etq, nucleo in NUCLEOS.items():                                   # con memoria: leen el contexto
        torch.manual_seed(seed)
        m = EHOCentral(dom, memory="completa", d_val=dv, core=nucleo)
        t = time.perf_counter()
        fit_central(m, tr, va, epochs=epochs, schedule=TASA)
        seg = time.perf_counter() - t
        m.eval()
        fila = {f"k={k}": evaluate_fewshot(m, te, k, seed) for k in (0, *KS)}
        fila.update(adaptacion="memoria", parametros=n_parametros(m), segundos_entrenamiento=round(seg, 1))
        m.compact()
        fila["parametros_compacto"] = n_parametros(m)
        anota(etq, fila)

    def sin_contexto(etq, m, seg):                                        # sin memoria: ajuste fino
        fila = {"k=0": evaluate_fewshot(m, te, 0, seed)}
        for k in KS:
            fila[f"k={k}"] = tuned_finetune(None, m, va_t, te, k, grid=REJILLA, seed=seed)
        fila.update(adaptacion="ajuste fino", parametros=n_parametros(m), segundos_entrenamiento=round(seg, 1))
        anota(etq, fila)

    torch.manual_seed(seed)
    m = EHOCentral(dom, memory="ninguna", d_val=dv)
    t = time.perf_counter()
    fit_central(m, tr, va, epochs=epochs, schedule=TASA)
    sin_contexto("eho_sin_memoria", m.eval(), time.perf_counter() - t)
    for nombre in OPERADORES:
        torch.manual_seed(seed)
        try:
            m = crear_operador(nombre, dom, ejemplo=tr)
        except ValueError as e:
            res["modelos"][nombre] = {"no_aplica": str(e)}
            print(nombre, "no aplica:", e, flush=True)
            continue
        log = fit_operador(m, tr, epochs=epochs, schedule=TASA)
        sin_contexto(nombre, m, log["segundos"])
    res["segundos"] = round(time.time() - t0, 1)
    res["procedencia"] = procedencia()
    json.dump(res, open(f"{RES}/lineas_base_{name}{ETQ}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
    print("listo", res["segundos"], "s")


if __name__ == "__main__":
    main()
