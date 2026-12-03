"""Línea de comandos del EHO: generar, entrenar, usar y hacer crecer modelos.

    python -m eho dominios
    python -m eho nuevo-dominio glucosa                 # crea dominios_propios/glucosa.py + configs/glucosa.yaml
    python -m eho config-ejemplo sangre -o configs/mi.yaml
    python -m eho entrenar configs/sangre.yaml -o modelos/hemotwin.eho
    python -m eho info modelos/hemotwin.eho
    python -m eho evaluar modelos/hemotwin.eho prueba.pt
    python -m eho predecir modelos/hemotwin.eho consulta.pt --contexto ctx.pt -o pred.pt
    python -m eho proponer modelos/hemotwin.eho candidatos.pt --presupuesto 4
    python -m eho incorporar modelos/hemotwin.eho nuevos.pt -o modelos/hemotwin_v2.eho

Memoria bayesiana (v0.10.4): personalizar con 2-5 mediciones, abstenerse con garantía y vigilar.

    python -m eho memoria modelos/hemotwin.eho --permitir-pickle -o modelos/hemotwin_mb.eho
    python -m eho predecir modelos/hemotwin_mb.eho consulta.pt --contexto ctx.pt --bayes --permitir-pickle
    python -m eho vigilar modelos/hemotwin_mb.eho pacientes.pt --permitir-pickle

Los archivos .pt son diccionarios de tensores con el formato de eho/dominios/base.py.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.getcwd())          # para dominios propios "paquete.modulo:Clase"


def _cargar_pt(ruta):
    return torch.load(ruta, map_location="cpu", weights_only=True)      # datos: solo tensores


def cmd_dominios(a):
    from .dominios import dominios_disponibles, REGISTRO
    for n in dominios_disponibles():
        cls = REGISTRO[n]
        print(f"{n:12s} d_point={cls.d_point} d_cond={cls.d_cond} campos={cls.n_fields} "
              f"escalares={cls.n_scalars} regímenes={cls.regimes}")


def cmd_nuevo_dominio(a):
    from .plantilla_dominio import PLANTILLA, CONFIG
    nombre = a.nombre.lower()
    clase = "".join(p.capitalize() for p in nombre.split("_"))
    carpeta = Path(a.carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "__init__.py").touch()
    archivo = carpeta / f"{nombre}.py"
    if archivo.exists() and not a.forzar:
        sys.exit(f"{archivo} ya existe (usa --forzar para reemplazarlo)")
    archivo.write_text(PLANTILLA.format(nombre=nombre, clase=clase), encoding="utf-8")
    Path("configs").mkdir(exist_ok=True)
    modulo = ".".join(carpeta.parts + (nombre,))
    cfg = Path("configs") / f"{nombre}.yaml"
    cfg.write_text(CONFIG.format(nombre=nombre, modulo=modulo, clase=clase), encoding="utf-8")
    print(f"creados {archivo} y {cfg}\nsiguiente: edita {archivo} y corre\n"
          f"  python -m eho entrenar {cfg} -o modelos/{nombre}.eho")


def cmd_config_ejemplo(a):
    from .config import Config
    from .dominios import crear_dominio
    cfg = Config()
    cfg.nombre = a.dominio
    cfg.dominio.nombre = a.dominio
    cfg.dominio.regimenes = list(crear_dominio(a.dominio).regimes[:2])
    if a.salida:
        cfg.guardar(a.salida)
        print(f"escrito {a.salida}")
    else:
        import yaml
        print(yaml.safe_dump(cfg.a_dict(), allow_unicode=True, sort_keys=False))


def cmd_entrenar(a):
    from .gemelo import Gemelo
    from .config import Config
    cfg = Config.desde_archivo(a.config)
    if a.dispositivo:
        cfg.entrenamiento.dispositivo = a.dispositivo
    if a.epocas:
        cfg.entrenamiento.epocas = a.epocas
    g = Gemelo(cfg).entrenar()
    if a.prueba:
        print(json.dumps(g.evaluar(_cargar_pt(a.prueba)), indent=1))
    # v0.9.5: por defecto se guarda un punto de control para REANUDAR (lleva los datos de repaso), porque
    # el flujo normal sigue con `incorporar`. Desde v0.9.4 un archivo de despliegue se niega a seguir
    # aprendiendo, y la línea de comandos guardaba despliegue: `incorporar` había dejado de funcionar.
    modo = "despliegue" if getattr(a, "despliegue", False) else "reanudar"
    ruta = g.guardar(a.salida or f"modelos/{cfg.nombre}.eho", modo=modo)
    print(f"modelo guardado en {ruta} (modo {modo})")
    if modo == "reanudar":
        print("Para usarlo con info, predecir, proponer o incorporar añada --permitir-pickle (es un archivo propio).")
    if modo == "reanudar":
        print("AVISO: este archivo contiene los datos de entrenamiento. Para compartirlo, use --despliegue.")


def _gemelo(ruta, dispositivo=None, permitir_pickle=False):
    from .gemelo import Gemelo
    return Gemelo.cargar(ruta, dispositivo, permitir_pickle=permitir_pickle)


def cmd_info(a):
    g = _gemelo(a.modelo, "cpu", getattr(a, "permitir_pickle", False))
    r = g.resumen()
    mb = getattr(g, "mem_bayes", None)
    r["memoria_bayesiana"] = None if mb is None else {
        "tipo": type(mb).__name__, "rango": mb.r,
        "certificados": {str(k): {"senal": c.senal, "compuesto": c.centinela is not None,
                                  "certificado": bool(c.info.get("certificado", False)),
                                  "cobertura_calibracion": c.info.get("cobertura_calibracion")}
                         for k, c in (getattr(g, "cert_bayes", None) or {}).items()},
        "centinela": getattr(g, "centinela_bayes", None) is not None}
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))


def cmd_evaluar(a):
    g = _gemelo(a.modelo, a.dispositivo, getattr(a, "permitir_pickle", False))
    datos = _cargar_pt(a.datos)
    print(json.dumps({"agentes": g.evaluar(datos, a.k), "colectivo": g.evaluar_colectivo(datos, a.k)}, indent=1))


def cmd_predecir(a):
    g = _gemelo(a.modelo, a.dispositivo, getattr(a, "permitir_pickle", False))
    if a.bayes:
        r = g.predecir_bayes(_cargar_pt(a.consulta), _cargar_pt(a.contexto) if a.contexto else None)
        if a.salida:
            torch.save({k: v for k, v in r.items() if torch.is_tensor(v)}, a.salida)
        print(json.dumps({"muestras": int(r["aceptado"].numel()), "aceptadas": int(r["aceptado"].sum()),
                          "certificado": r["certificado"], "regla_compuesta": r["compuesto"],
                          "p_centinela_contexto": r["p_centinela_contexto"],
                          "escalares": r["escalares"][: a.mostrar].tolist(),
                          "desviacion": r["desviacion"][: a.mostrar].tolist(),
                          "aceptado": r["aceptado"][: a.mostrar].tolist()}, indent=1))
        return
    r = g.predecir(_cargar_pt(a.consulta), _cargar_pt(a.contexto) if a.contexto else None)
    if a.salida:
        torch.save(r, a.salida)
    print(json.dumps({"muestras": int(r["aceptado"].numel()),
                      "aceptadas_por_la_colmena": int(r["aceptado"].sum()),
                      "escalares": r["escalares"][: a.mostrar].tolist(),
                      "aceptado": r["aceptado"][: a.mostrar].tolist()}, indent=1))


def cmd_proponer(a):
    g = _gemelo(a.modelo, a.dispositivo, getattr(a, "permitir_pickle", False))
    elegidos = g.proponer(_cargar_pt(a.candidatos), a.presupuesto)
    print(json.dumps({"elegidos": elegidos,
                      "mensaje": "nada vale la pena simular" if not elegidos else f"{len(elegidos)} a simular"},
                     ensure_ascii=False, indent=1))


def cmd_memoria(a):
    """Ajusta la memoria bayesiana, su certificado (por defecto, regla compuesta con la señal de contexto)
    y su centinela. Necesita los datos de entrenamiento: un archivo guardado en modo reanudar."""
    g = _gemelo(a.modelo, a.dispositivo, getattr(a, "permitir_pickle", False))
    g.ajustar_memoria_bayesiana(r=a.rango, pasos=a.pasos)
    info = g.calibrar_bayes(senal=a.senal, compuesto=not a.simple, alpha_centinela=a.alpha)
    g.calibrar_centinela_bayes(alpha=a.alpha)
    modo = "despliegue" if a.despliegue else "reanudar"
    ruta = g.guardar(a.salida or a.modelo, modo=modo)
    print(json.dumps({"memoria": type(g.mem_bayes).__name__, "senal": a.senal, "compuesto": not a.simple,
                      "certificados": {str(k): {c: v.get(c) for c in ("certificado", "cobertura_calibracion",
                                                                    "tasa_fallo_sin_abstencion")}
                                       for k, v in info.items()},
                      "guardado": str(ruta), "modo": modo}, ensure_ascii=False, indent=1))


def cmd_vigilar(a):
    g = _gemelo(a.modelo, a.dispositivo, getattr(a, "permitir_pickle", False))
    v = g.vigilar_bayes(_cargar_pt(a.datos))
    print(json.dumps({"pacientes": [{"episodio": int(e), "estado": s, "p_valor": float(p)}
                                    for e, s, p in zip(v["episodios"], v["estados"], v["p_valor"])]},
                     ensure_ascii=False, indent=1))


def cmd_incorporar(a):
    g = _gemelo(a.modelo, a.dispositivo, getattr(a, "permitir_pickle", False))
    if a.repaso:
        g.datos_entrenamiento = [_cargar_pt(p) for p in a.repaso]
    g.incorporar(_cargar_pt(a.nuevos))
    modo = "despliegue" if getattr(a, "despliegue", False) else "reanudar"
    print(f"modelo actualizado en {g.guardar(a.salida or a.modelo, modo=modo)} (modo {modo})")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m eho", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("dominios", help="lista los dominios registrados"); s.set_defaults(f=cmd_dominios)
    s = sub.add_parser("nuevo-dominio", help="crea la plantilla de un dominio nuevo y su configuración")
    s.add_argument("nombre"); s.add_argument("--carpeta", default="dominios_propios")
    s.add_argument("--forzar", action="store_true"); s.set_defaults(f=cmd_nuevo_dominio)
    s = sub.add_parser("config-ejemplo", help="escribe una configuración con todos los valores por defecto")
    s.add_argument("dominio"); s.add_argument("-o", "--salida"); s.set_defaults(f=cmd_config_ejemplo)
    s = sub.add_parser("entrenar", help="genera y entrena un modelo a partir de una configuración")
    s.add_argument("config"); s.add_argument("-o", "--salida"); s.add_argument("--dispositivo")
    s.add_argument("--epocas", type=int); s.add_argument("--prueba", help="datos .pt para evaluar al final")
    s.add_argument("--despliegue", action="store_true",
                   help="guardar solo para inferencia (sin datos; no podrá seguir aprendiendo ni ajustar la memoria)")
    s.set_defaults(f=cmd_entrenar)
    for nombre, fn, ayuda in [("info", cmd_info, "resumen del modelo"),
                              ("evaluar", cmd_evaluar, "error con k ejemplos de contexto"),
                              ("predecir", cmd_predecir, "predicción colectiva con abstención"),
                              ("proponer", cmd_proponer, "qué casos vale la pena simular o medir"),
                              ("incorporar", cmd_incorporar, "aprender casos nuevos sin olvidar"),
                              ("memoria", cmd_memoria, "ajustar memoria bayesiana, certificado y centinela"),
                              ("vigilar", cmd_vigilar, "estado de cada paciente según el centinela bayesiano")]:
        s = sub.add_parser(nombre, help=ayuda)
        s.add_argument("modelo")
        s.add_argument("--dispositivo")
        s.add_argument("--permitir-pickle", action="store_true",
                       help="cargar un punto de control de entrenamiento (pickle). Solo archivos propios: "
                            "un pickle ajeno puede ejecutar código")
        if nombre == "evaluar":
            s.add_argument("datos"); s.add_argument("-k", type=int, default=2)
        if nombre == "predecir":
            s.add_argument("consulta"); s.add_argument("--contexto"); s.add_argument("-o", "--salida")
            s.add_argument("--mostrar", type=int, default=5)
            s.add_argument("--bayes", action="store_true",
                           help="usar la memoria bayesiana (con su desviación y su certificado) en vez de la colmena")
        if nombre == "memoria":
            s.add_argument("-o", "--salida"); s.add_argument("--rango", type=int, default=4)
            s.add_argument("--pasos", type=int, default=400)
            s.add_argument("--senal", default="bayes+contexto",
                           choices=["bayes", "bayes+ensamble", "bayes+contexto", "bayes+ensamble+contexto"])
            s.add_argument("--simple", action="store_true", help="certificado sin la compuerta del centinela")
            s.add_argument("--alpha", type=float, default=0.1, help="falsas alarmas del centinela")
            s.add_argument("--despliegue", action="store_true", help="guardar solo para inferencia")
        if nombre == "vigilar":
            s.add_argument("datos")
        if nombre == "proponer":
            s.add_argument("candidatos"); s.add_argument("--presupuesto", type=int)
        if nombre == "incorporar":
            s.add_argument("nuevos"); s.add_argument("-o", "--salida")
            s.add_argument("--repaso", nargs="*", help="datos de entrenamiento originales para repasar")
        if nombre == "incorporar":
            s.add_argument("--despliegue", action="store_true",
                           help="guardar solo para inferencia (sin datos; no podrá seguir aprendiendo)")
        s.set_defaults(f=fn)
    a = p.parse_args(argv)
    try:
        a.f(a)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        if os.environ.get("EHO_DEBUG"):
            raise
        msg = str(e)
        if "formato seguro" in msg:
            msg += " Desde la línea de comandos: añada --permitir-pickle."
        sys.exit(f"error: {msg}  (EHO_DEBUG=1 muestra el detalle)")


if __name__ == "__main__":
    main()
