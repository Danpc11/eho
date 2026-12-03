"""Lanza la rejilla de experimentos del artículo en el clúster: 10 semillas, una GPU por trabajo.

    PYTHONPATH=. python3 experiments/rejilla.py --gpus 0,1,2,3 --semillas 0-9             # ensayo
    PYTHONPATH=. python3 experiments/rejilla.py --gpus 0,1,2,3 --semillas 0-9 --definitivo  # para el artículo

Cada trabajo corre con EHO_DEVICE=cuda:<g> y escribe su JSON en la carpeta de la CAMPAÑA
(corridas/v<versión>/ por defecto, o --salida). No se usa results/: ahí están los resultados de
versiones anteriores, que antes hacían que la rejilla se saltara semillas y mezclaba versiones (v0.10.1).
Los trabajos que ya tienen JSON en la carpeta de la campaña se saltan (se puede relanzar tras un corte).

--definitivo exige prerregistro confirmado y repositorio sin cambios pendientes, y toma las semillas del
prerregistro. Sangre se entrena con decaimiento coseno (--tasa-sangre), como en v0.9.1.
Sin gestor de colas: corre dentro de tmux.  Después:  python3 analisis/estadistica.py --dir <carpeta>
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
PARADA = "valor_codicioso,colmena_v08,colmena_medida"
# experimento -> (script, plantilla de salida, lleva sufijo de tasa, argumentos extra, entorno extra)
EXPERIMENTOS = {
    "novedad": ("exp_novedad.py", "novedad_{d}{t}_s{s}.json", True, [], {}),
    "pocos_ejemplos": ("exp_pocos_ejemplos.py", "pocos_ejemplos_{d}{t}_s{s}.json", True, [], {}),
    "lineas_base": ("exp_lineas_base.py", "lineas_base_{d}{t}_s{s}.json", True, [], {}),
    "sistema": ("exp_sistema_sobre_predictor.py", "sistema_{d}{t}_s{s}.json", True, [], {}),
    "eficiencia": ("exp_eficiencia.py", "eficiencia_{d}{t}_s{s}.json", True, [], {}),
    "presupuesto": ("exp_presupuesto.py", "presupuesto_{d}_s{s}.json", False, [], {}),
    "parada": ("exp_presupuesto.py", "presupuesto_{d}_s{s}_" + PARADA.replace(",", "-") + "_agota2.json", False,
               [PARADA], {"EHO_AGOTA": "2"}),
    "abstencion": ("exp_abstencion.py", "abstencion_{d}_s{s}.json", False, [], {}),
    "memoria_bayes": ("exp_memoria_bayes.py", "memoria_bayes_{d}_s{s}.json", False, [], {}),
    "gemelo_bayes": ("exp_gemelo_bayes.py", "gemelo_bayes_{d}{t}_s{s}.json", True, [], {}),
    "prediccion_colectiva": ("exp_prediccion_colectiva.py", "prediccion_colectiva_{d}_s{s}.json", False, [], {}),
}


def rango(txt):
    if "-" in txt:
        a, b = txt.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in txt.split(",")]


def main():
    from eho import __version__
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--semillas", default="0-9")
    ap.add_argument("--experimentos", default=",".join(EXPERIMENTOS))
    ap.add_argument("--dominios", default="sangre,burgers1d,edp1d")
    ap.add_argument("--epocas", default="20")
    ap.add_argument("--salida", default=f"corridas/v{__version__}")
    ap.add_argument("--tasa-sangre", default="coseno", choices=["coseno", "constante"])
    ap.add_argument("--definitivo", action="store_true")
    ap.add_argument("--hilos", type=int, default=4, help="hilos de CPU por trabajo (total = hilos x GPU)")
    a = ap.parse_args()
    semillas = rango(a.semillas)
    if a.definitivo:
        from eho.preregistro import exigir_confirmado
        from eho.procedencia import procedencia
        semillas = list(exigir_confirmado()["semillas"])
        os.environ["EHO_DEFINITIVO"] = "1"
        procedencia()                                  # falla aquí, antes de lanzar, si git no está limpio
    salida = Path(a.salida)
    (salida / "logs").mkdir(parents=True, exist_ok=True)
    gpus = a.gpus.split(",")
    cola = []
    for e, d, s in itertools.product(a.experimentos.split(","), a.dominios.split(","), semillas):
        script, plantilla, con_tasa, extra, env_extra = EXPERIMENTOS[e]
        tasa = a.tasa_sangre if d == "sangre" else "constante"
        destino = salida / plantilla.format(d=d, s=s, t="cos" if (con_tasa and tasa == "coseno") else "")
        if not destino.exists():
            cola.append((e, d, s, script, extra, {**env_extra, "EHO_TASA": tasa}))
    print(f"{len(cola)} trabajos pendientes en {len(gpus)} GPU; resultados en {salida}", flush=True)
    activos, fallidos = {}, []
    while cola or activos:
        for g in gpus:
            if g not in activos and cola:
                e, d, s, script, extra, env_extra = cola.pop(0)
                env = {**os.environ, **env_extra, "EHO_DEVICE": f"cuda:{g}" if g != "cpu" else "cpu",
                       "PYTHONPATH": ".", "EHO_RESULTADOS": str(salida), "EHO_HILOS": str(a.hilos),
                       "OMP_NUM_THREADS": str(a.hilos), "MKL_NUM_THREADS": str(a.hilos)}
                cmd = [sys.executable, f"experiments/{script}", d, str(s), a.epocas, *extra]
                log = open(salida / "logs" / f"{e}_{d}_s{s}.log", "w")
                activos[g] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), (e, d, s), log)
                print(f"GPU {g}: {e} {d} s{s}", flush=True)
        for g, (p, job, log) in list(activos.items()):
            if p.poll() is not None:
                log.close()
                print(f"GPU {g}: terminó {job} (código {p.returncode})", flush=True)
                if p.returncode != 0:
                    fallidos.append(job)
                del activos[g]
        time.sleep(5)
    if fallidos:                                       # antes un fallo pasaba inadvertido entre los mensajes
        print(f"\n{len(fallidos)} trabajos FALLARON (ver {salida}/logs): {fallidos}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
