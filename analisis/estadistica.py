"""Resume los JSON de results/ con la estadística que pide el plan: media, IC 95 % por bootstrap
entre semillas y prueba de Wilcoxon pareada (por semilla) contra la línea base de referencia.

    python3 analisis/estadistica.py            # imprime tablas en Markdown
    python3 analisis/estadistica.py --dir corridas/v0.10.2     # una campaña de la rejilla

v0.10.2: resume también líneas base, memoria bayesiana, abstención, predicción colectiva y eficiencia, y
aplica la prueba de no inferioridad con el margen del prerregistro (necesita 5 semillas pareadas o más).
"""
import argparse
import os
import glob
import json
import re
from collections import defaultdict

import numpy as np


DIR = os.environ.get("EHO_RESULTADOS", "results")


def ic_bootstrap(x, n=5000, nivel=0.95, seed=0):
    x = np.asarray(x, float)
    if x.size < 2:
        return float(x.mean()) if x.size else float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, x.size)).mean(1)
    return float(x.mean()), float(np.quantile(m, (1 - nivel) / 2)), float(np.quantile(m, 1 - (1 - nivel) / 2))


def wilcoxon(a, b):
    """p-valor bilateral de Wilcoxon pareado (scipy); nan si hay menos de 5 pares."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 5 or np.allclose(a, b):
        return float("nan")
    from scipy.stats import wilcoxon as w
    return float(w(a, b).pvalue)


def no_inferioridad(nuevo, referencia, margen, nivel=0.95, metodo="t"):
    """Prueba de NO INFERIORIDAD pareada por semilla (menor es mejor). Δ_s = nuevo_s - referencia_s.

    nuevo y referencia: diccionarios {semilla: valor} (recomendado: el emparejamiento es explícito) o
    vectores de la misma longitud y en el mismo orden de semillas. Se usan solo las semillas presentes en
    ambos. El margen (deterioro máximo aceptable) debe fijarse ANTES de ver los datos.
    Se declara no inferioridad si el límite superior unilateral de la media de Δ es < margen.
      metodo="t": intervalo t de Student pareado (supone Δ aproximadamente normal; con pocas semillas es
                  más fiable que el bootstrap percentil, que subcubre).
      metodo="bootstrap": percentil; úselo con muchas semillas.
    Qué demuestra: que lo nuevo no es peor que la referencia por más del margen. NO demuestra
    equivalencia (para eso hacen falta dos pruebas unilaterales, TOST, con margen a ambos lados).
    v0.9.7: antes no se comprobaba el emparejamiento y NumPy difundía un solo valor contra cinco."""
    if isinstance(nuevo, dict) != isinstance(referencia, dict):
        raise ValueError("no_inferioridad: pase dos diccionarios {semilla: valor} o dos vectores")
    if isinstance(nuevo, dict):
        semillas = sorted(set(nuevo) & set(referencia))
        x = np.array([nuevo[s] for s in semillas], dtype=float)
        y = np.array([referencia[s] for s in semillas], dtype=float)
    else:
        x, y = np.asarray(nuevo, dtype=float), np.asarray(referencia, dtype=float)
        semillas = list(range(x.size))
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("no_inferioridad: se requieren vectores de una dimensión")
        if x.shape != y.shape:
            raise ValueError(f"no_inferioridad: semillas no pareadas ({x.size} frente a {y.size})")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("no_inferioridad: hay resultados no finitos")
    if not (np.isfinite(margen) and margen > 0):
        raise ValueError("no_inferioridad: el margen debe ser finito y positivo")
    d = x - y
    base = {"n": int(d.size), "semillas": semillas, "delta_media": float(d.mean()) if d.size else float("nan"),
            "margen": margen, "metodo": metodo}
    if d.size < 5:
        return {**base, "limite_superior": float("nan"), "no_inferior": None,
                "nota": "se necesitan al menos 5 semillas pareadas"}
    if metodo == "t":
        from scipy.stats import t
        sup = float(d.mean() + t.ppf(nivel, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size))
    elif metodo == "bootstrap":
        sup = float(np.quantile(np.random.default_rng(0).choice(d, (10000, d.size)).mean(1), nivel))
    else:
        raise ValueError("metodo debe ser 't' o 'bootstrap'")
    return {**base, "limite_superior": sup, "no_inferior": bool(sup < margen)}


def fmt(m, lo, hi, d=3):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(lo) else f"{m:.{d}f}"


def cargar(patron):
    out = defaultdict(dict)
    for f in glob.glob(patron):
        mt = re.search(r"_([a-z0-9]+)_s(\d+)\.json$", f)
        if mt:
            out[mt.group(1)][int(mt.group(2))] = json.load(open(f))
    return out


def novedad():
    datos = cargar(DIR + "/novedad_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        dets = list(por_semilla[semillas[0]]["detectores"])
        print(f"\n### Novedad — {dom} ({len(semillas)} semillas): AUROC media [IC 95 %]\n")
        print("| Detector | Cambio visible | Cambio oculto |\n| --- | --- | --- |")
        for d in dets:
            cel = []
            for sh in ("visible", "oculto"):
                x = [por_semilla[s]["detectores"][d][sh]["auroc"] for s in semillas]
                cel.append(fmt(*ic_bootstrap(x), d=2))
            print(f"| {d} | {cel[0]} | {cel[1]} |")


def presupuesto(ref="aleatoria"):
    datos = cargar(DIR + "/presupuesto_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        estr = list(por_semilla[semillas[0]]["estrategias"])
        print(f"\n### Qué simular — {dom} ({len(semillas)} semillas): error en lo nuevo al final\n")
        print(f"| Estrategia | Simulaciones | Escalares, nuevo | Campos, nuevo | Escalares, conocido | p vs {ref} |")
        print("| --- | --- | --- | --- | --- | --- |")
        fin = lambda e, k: [por_semilla[s]["estrategias"][e][-1][k] for s in semillas]
        for e in estr:
            p = wilcoxon(fin(e, "nuevo_escalares"), fin(ref, "nuevo_escalares")) if e != ref else float("nan")
            print(f"| {e} | {np.mean(fin(e, 'acumuladas')):.1f} | {fmt(*ic_bootstrap(fin(e, 'nuevo_escalares')))} | "
                  f"{fmt(*ic_bootstrap(fin(e, 'nuevo_campos')))} | {fmt(*ic_bootstrap(fin(e, 'conocido_escalares')))} | "
                  f"{p:.3g} |")
        for k, txt in (("a_mismas_sim", "frente al codicioso con las mismas simulaciones"),
                       ("perdida_por_parar", "frente al codicioso con el presupuesto completo")):
            arr = [por_semilla[s]["colmena_paro"][k] for s in semillas if "colmena_paro" in por_semilla[s]]
            if arr:
                print(f"\nColmena, error en lo nuevo {txt}: {fmt(*ic_bootstrap(arr), d=4)}")


def pocos_ejemplos():
    datos = cargar(DIR + "/pocos_ejemplos_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        vars_ = list(por_semilla[semillas[0]]["variantes"])
        print(f"\n### Pocos ejemplos — {dom} ({len(semillas)} semillas): error escalar\n")
        print("| Variante | k = 1 | k = 2 | k = 5 |\n| --- | --- | --- | --- |")
        for v in vars_:
            cel = []
            for k in (1, 2, 5):
                x = [por_semilla[s]["variantes"][v][f"k={k}"]["escalares_MAE"] for s in semillas
                     if v in por_semilla[s]["variantes"]]
                cel.append(fmt(*ic_bootstrap(x), d=4))
            print(f"| {v} | {' | '.join(cel)} |")
        E = lambda v, k: {s: por_semilla[s]["variantes"][v][f"k={k}"]["escalares_MAE"] for s in semillas
                          if v in por_semilla[s]["variantes"]}
        if "ajuste_fino_afinado" in vars_:
            for v in vars_:
                if v.startswith("memoria_") and v != "memoria_ninguna":
                    print(f"\n{v} frente a ajuste fino afinado, k = 2: {frase_ni(E(v, 2), E('ajuste_fino_afinado', 2))}")


def margen_prerregistrado():
    """Margen relativo y nivel de la prueba de no inferioridad, del prerregistro (0.10 y 0.95 si falta)."""
    try:
        import sys
        sys.path.insert(0, ".")
        from eho.preregistro import cargar as pre
        ni = pre().get("no_inferioridad", {})
        return float(ni.get("margen_relativo", 0.10)), float(ni.get("nivel", 0.95)), ni.get("metodo", "t")
    except Exception:
        return 0.10, 0.95, "t"


def frase_ni(nuevo, referencia):
    """Resultado de no inferioridad con el margen prerregistrado (relativo al error medio de la referencia)."""
    rel, nivel, metodo = margen_prerregistrado()
    comunes = sorted(set(nuevo) & set(referencia))
    if not comunes:
        return "sin semillas pareadas"
    margen = rel * float(np.mean([referencia[s] for s in comunes]))
    if not margen > 0:
        return "margen nulo"
    r = no_inferioridad(nuevo, referencia, margen, nivel=nivel, metodo=metodo)
    if r["no_inferior"] is None:
        return f"Δ = {r['delta_media']:+.4f}; no evaluable con {r['n']} semillas (mínimo 5)"
    return (f"Δ = {r['delta_media']:+.4f}, límite superior {r['limite_superior']:+.4f}, margen {margen:.4f}: "
            + ("NO INFERIOR" if r["no_inferior"] else "no se demuestra no inferioridad"))


NOMBRES_LB = {"eho": "EHO (núcleo de Hopfield)", "eho_nucleo_atencion": "EHO, núcleo de atención",
              "eho_atencion_compartida": "EHO, atención compartida", "eho_sin_nucleo": "EHO, sin núcleo",
              "eho_sin_memoria": "EHO, sin memoria", "mlp_por_punto": "MLP por punto", "fno": "FNO",
              "deeponet": "DeepONet", "transolver": "Transolver"}


def lineas_base():
    """Tabla de modelos (v0.10.2): error escalar y de campos con k = 0, 2 y 5, y no inferioridad del EHO."""
    datos = cargar(DIR + "/lineas_base_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        modelos = list(por_semilla[semillas[0]]["modelos"])
        print(f"\n### Líneas base y ablación del núcleo — {dom} ({len(semillas)} semillas)\n")
        print("| Modelo | Adaptación | Parámetros | Escalares k=0 | k=2 | k=5 | Campos k=0 | k=5 | Entrenar (s) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        val = lambda m, k, c: {s: por_semilla[s]["modelos"][m][f"k={k}"][c] for s in semillas
                               if "no_aplica" not in por_semilla[s]["modelos"].get(m, {"no_aplica": 1})}
        for m in modelos:
            f0 = por_semilla[semillas[0]]["modelos"][m]
            if "no_aplica" in f0:
                print(f"| {NOMBRES_LB.get(m, m)} | no aplica (sin malla regular) | | | | | | | |")
                continue
            c = lambda k, cl: fmt(*ic_bootstrap(list(val(m, k, cl).values())))
            seg = np.mean([por_semilla[s]["modelos"][m]["segundos_entrenamiento"] for s in semillas])
            par = f0.get("parametros_compacto", f0["parametros"])
            print(f"| {NOMBRES_LB.get(m, m)} | {f0['adaptacion']} | {par:,} | {c(0, 'escalares_MAE')} | "
                  f"{c(2, 'escalares_MAE')} | {c(5, 'escalares_MAE')} | {c(0, 'campos_L2rel')} | "
                  f"{c(5, 'campos_L2rel')} | {seg:.0f} |")
        print("\nNo inferioridad del EHO (núcleo de Hopfield), error escalar con k = 5, margen del prerregistro:\n")
        for m in modelos:
            if m != "eho" and val(m, 5, "escalares_MAE"):
                print(f"- frente a {NOMBRES_LB.get(m, m)}: {frase_ni(val('eho', 5, 'escalares_MAE'), val(m, 5, 'escalares_MAE'))}")


def sistema():
    """Memoria bayesiana (escalares y campos) y abstención sobre varios predictores base (v0.10.3)."""
    datos = cargar(DIR + "/sistema_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        bases = [b for b in por_semilla[semillas[0]]["bases"] if "no_aplica" not in por_semilla[semillas[0]]["bases"][b]]
        V = lambda b, a, k, c: {s: por_semilla[s]["bases"][b][a][f"k={k}"][c] for s in semillas}
        ic = lambda d: fmt(*ic_bootstrap(list(d.values())))
        print(f"\n### Memoria bayesiana sobre cada predictor — {dom} ({len(semillas)} semillas)\n")
        print("| Predictor base | Escalares: sin mediciones | propia k=5 | bayesiana k=2 | bayesiana k=5 | "
              "Campos: sin mediciones | propia k=5 | bayesiana k=5 | Cobertura 95 % (k=2) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for b in bases:
            e, f = "escalares_MAE", "campos_L2rel"
            print(f"| {NOMBRES_LB.get(b, b)} | {ic(V(b, 'bayes', 0, e))} | {ic(V(b, 'propia', 5, e))} | "
                  f"{ic(V(b, 'bayes', 2, e))} | {ic(V(b, 'bayes', 5, e))} | {ic(V(b, 'bayes', 0, f))} | "
                  f"{ic(V(b, 'propia', 5, f))} | {ic(V(b, 'bayes', 5, f))} | "
                  f"{np.mean(list(V(b, 'bayes', 2, 'cobertura_95').values())):.2f} |")
        print("\nPropia: lectura de memoria en el EHO; ajuste fino afinado en los demás.\n")
        print("| Predictor base | Fallan (k=2) | AUROC de fallo de la desviación | Fallan en la mitad más segura |")
        print("| --- | --- | --- | --- |")
        for b in bases:
            A = lambda c: [por_semilla[s]["bases"][b]["abstencion_k=2"][c] for s in semillas]
            print(f"| {NOMBRES_LB.get(b, b)} | {np.mean(A('tasa_fallo')):.3f} | {fmt(*ic_bootstrap([x for x in A('auroc_fallo') if x == x]), d=2)} | "
                  f"{np.mean(A('fallo_en_mitad_mas_segura')):.3f} |")
        print()
        for b in bases:
            print(f"- {NOMBRES_LB.get(b, b)}, bayesiana frente a propia, escalares k = 5: "
                  f"{frase_ni(V(b, 'bayes', 5, 'escalares_MAE'), V(b, 'propia', 5, 'escalares_MAE'))}")


def memoria_bayes():
    datos = cargar(DIR + "/memoria_bayes_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        print(f"\n### Memoria bayesiana — {dom} ({len(semillas)} semillas): error escalar\n")
        print("| Variante | k = 0 | k = 1 | k = 2 | k = 5 |\n| --- | --- | --- | --- | --- |")
        A = lambda v, k: {s: por_semilla[s]["A_pocos_ejemplos"][v][str(k)] for s in semillas}
        for v in por_semilla[semillas[0]]["A_pocos_ejemplos"]:
            print(f"| {v} | " + " | ".join(fmt(*ic_bootstrap(list(A(v, k).values())), d=4) for k in (0, 1, 2, 5)) + " |")
        cob = [por_semilla[s]["A_cobertura_95_bayes"]["2"] for s in semillas]
        print(f"\nCobertura del intervalo del 95 % con k = 2: {fmt(*ic_bootstrap(cob), d=3)}")
        print(f"Memoria bayesiana frente a memoria del EHO, k = 2: {frase_ni(A('bayes', 2), A('memoria_eho', 2))}")
        print("\n| Qué medir | 1 medición | 2 | 3 |\n| --- | --- | --- | --- |")
        for v, fila in por_semilla[semillas[0]]["B_que_medir"].items():
            print(f"| {v} | " + " | ".join(fmt(*ic_bootstrap([por_semilla[s]["B_que_medir"][v][k] for s in semillas]), d=4)
                                           for k in fila) + " |")


def abstencion():
    datos = cargar(DIR + "/abstencion_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        fallo = [por_semilla[s]["tasa_fallo_prueba"] for s in semillas]
        print(f"\n### Abstención — {dom} ({len(semillas)} semillas); fallan sin abstenerse: {fmt(*ic_bootstrap(fallo))}\n")
        print("| Señal | AUROC de fallo | Semillas con certificado | Cobertura certificada | Riesgo real |")
        print("| --- | --- | --- | --- | --- |")
        for m in por_semilla[semillas[0]]["metodos"]:
            g = lambda k: np.array([por_semilla[s]["metodos"][m][k] for s in semillas if m in por_semilla[s]["metodos"]], float)
            cert = g("certificado") > 0
            rr = g("riesgo_real")[cert]
            print(f"| {m} | {fmt(*ic_bootstrap(g('auroc_fallo')), d=2)} | {int(cert.sum())}/{cert.size} | "
                  f"{g('cobertura_certificada').mean():.2f} | {(f'{rr.mean():.3f}' if rr.size else 'no aplica')} |")


def prediccion_colectiva():
    datos = cargar(DIR + "/prediccion_colectiva_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        modos = por_semilla[semillas[0]]["modos"]
        grupos = list(next(iter(modos.values())))
        print(f"\n### Predicción colectiva — {dom} ({len(semillas)} semillas): error escalar\n")
        print("| Modo | " + " | ".join(grupos) + " |\n| --- |" + " --- |" * len(grupos))
        E = lambda m, g: {s: por_semilla[s]["modos"][m][g]["MAE"] for s in semillas}
        for m in modos:
            print(f"| {m} | " + " | ".join(fmt(*ic_bootstrap(list(E(m, g).values()))) for g in grupos) + " |")
        for m in modos:
            if m != "media":
                print(f"\n{m} frente a media ({grupos[-1]}): {frase_ni(E(m, grupos[-1]), E('media', grupos[-1]))}")


def eficiencia():
    datos = cargar(DIR + "/eficiencia_*_s*.json")
    for dom, por_semilla in sorted(datos.items()):
        semillas = sorted(por_semilla)
        curva = por_semilla[semillas[0]]["curva"]
        ns = list(next(iter(curva.values())))
        print(f"\n### Eficiencia de datos — {dom} ({len(semillas)} semillas): error escalar con k = 5 según "
              f"los pacientes de entrenamiento por régimen\n")
        print("| Memoria | " + " | ".join(ns) + " |\n| --- |" + " --- |" * len(ns))
        for m in curva:
            print(f"| {m} | " + " | ".join(fmt(*ic_bootstrap([por_semilla[s]["curva"][m][n]["k=5"]["escalares_MAE"]
                                                              for s in semillas if n in por_semilla[s]["curva"][m]]))
                                           for n in ns) + " |")


def agotamiento():
    """Reserva que se agota: simulaciones gastadas y error final de la colmena v0.8 frente al codicioso."""
    fs = sorted(glob.glob(DIR + "/presupuesto_*_agota*.json"))
    if not fs:
        return
    print("\n### Regla de parada con reserva que se agota\n")
    print("| Dominio | Semilla | Codicioso: sim. / error | Colmena v0.8: sim. / error | Ahorro | Pérdida |")
    print("| --- | --- | --- | --- | --- | --- |")
    for f in fs:
        r = json.load(open(f))
        if not {"valor_codicioso", "colmena_v08"} <= set(r["estrategias"]):
            continue                      # corrida con otras estrategias: antes esto abortaba el resumen
        g, c = r["estrategias"]["valor_codicioso"][-1], r["estrategias"]["colmena_v08"][-1]
        print(f"| {r['dominio']} | {r['semilla']} | {g['acumuladas']} / {g['nuevo_escalares']:.3f} | "
              f"{c['acumuladas']} / {c['nuevo_escalares']:.3f} | {1 - c['acumuladas'] / g['acumuladas']:.0%} | "
              f"{c['nuevo_escalares'] - g['nuevo_escalares']:+.3f} |")


def ecologia():
    fs = sorted(glob.glob(DIR + "/ecologia_s*.json"))
    if not fs:
        return
    rs = [json.load(open(f)) for f in fs]
    print(f"\n### Ecología en aprendizaje continuo ({len(rs)} semillas)\n")
    print("| Variante | Error final medio | Olvido en sano | Especies | Pares que coexisten (Chesson) |")
    print("| --- | --- | --- | --- | --- |")
    for v in rs[0]["variantes"]:
        fin = [r["variantes"][v]["error_final_medio"] for r in rs]
        olv = [r["variantes"][v]["olvido_sano"] for r in rs]
        esp = [r["variantes"][v]["etapas"][-1]["especies"] for r in rs]
        ch = [r["variantes"][v]["etapas"][-1].get("chesson", {}).get("fraccion_coexistencia", float("nan")) for r in rs]
        print(f"| {v} | {fmt(*ic_bootstrap(fin))} | {fmt(*ic_bootstrap(olv))} | {np.mean(esp):.1f} | {np.nanmean(ch):.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DIR, help="carpeta de la campaña (la que usó la rejilla)")
    DIR = ap.parse_args().dir
    novedad()
    presupuesto()
    pocos_ejemplos()
    lineas_base()
    sistema()
    memoria_bayes()
    abstencion()
    prediccion_colectiva()
    eficiencia()
    agotamiento()
    ecologia()
