# eho

**Gemelos digitales personalizados con pocas mediciones, que saben cuándo no confiar en sí mismos.**

Repositorio: https://github.com/Danpc11/eho · Versión 0.10.4 (3 de diciembre de 2026)

> **Estado.** Todo está probado solo con datos sintéticos, con 1 a 10 semillas y con el prerregistro sin
> confirmar: **ningún resultado es citable todavía.** Qué falta y en qué orden: `docs/AUDITORIA_v0.10.md`.

## Qué es

Un sistema en PyTorch que toma un modelo físico aprendido (un *operador neuronal* entrenado con
simulaciones de muchos pacientes) y le añade tres capacidades:

1. **Personalizar con pocas mediciones.** Con 2 a 5 mediciones de un paciente nuevo, una *memoria
   bayesiana de bajo rango* infiere lo que distingue a ese paciente y corrige las predicciones de
   escalares (p. ej. viscosidad aparente) y de campos (perfiles completos), con su incertidumbre. No
   reentrena nada: es una fórmula cerrada que tarda milisegundos.
2. **Abstenerse con garantía.** Un *certificado* estadístico (Learn-then-Test) decide qué predicciones
   aceptar de modo que, entre las aceptadas, la fracción que falla la tolerancia no pase de un riesgo
   fijado (p. ej. 10 %), con probabilidad ≥ 1 − δ.
3. **Avisar cuando el paciente no se parece a nada conocido.** Un *centinela* da un p-valor por paciente
   con falsas alarmas controladas. Combinado con el certificado (regla compuesta), rechaza a los
   pacientes fuera de dominio, que es justo donde la garantía no aplica.

Funciona sobre **cualquier predictor base** que exponga sus rasgos internos: el EcoHopfield Operator
(EHO) con el que empezó el proyecto, FNO, DeepONet, Transolver o un ensamble de ellos.

## Para qué sirve

El caso que lo motiva es la **hemorreología**: predecir cómo fluye la sangre de un paciente (viscosidad
aparente en vasos de distintos diámetros, capa libre de células) a partir de unas pocas mediciones de
laboratorio, cuando la mecánica de sus glóbulos rojos (rigidez, agregación) no se puede medir
directamente y cambia con la enfermedad (sano, prediabetes, diabetes tipo 2).

Sirve igual para cualquier problema con esta forma:

- muchos **episodios** (pacientes, fluidos, materiales), cada uno con parámetros **ocultos**;
- un simulador o un conjunto de simulaciones para aprender la física general;
- **pocas mediciones** del caso que interesa, y la necesidad de saber **cuándo la predicción es fiable**.

Incluye además una fábrica de modelos (configuración declarativa y línea de comandos), aprendizaje
continuo (`incorporar`), decisión de qué simular o medir después, y una regla para dejar de simular.

## Cómo funciona

```
condiciones x ──► predictor base (ensamble) ──► μ(x), rasgos h(x)
                                                    │
mediciones del paciente (k = 2-5) ──► memoria bayesiana: posterior N(m_k, Σ_k) del estado latente z_p
                                                    │
                                    predicción ŷ(x*) = μ(x*) + J(x*) m_k  ± desviación
                                                    │
                   centinela del contexto ──► ¿alarma? ──► sí: abstenerse
                                                    │ no
                   certificado LTT ──► ¿confianza ≥ umbral certificado? ──► aceptar / abstenerse
```

La matemática completa, qué está demostrado y qué solo está medido: **`docs/TEORIA.md`**.

## Instalación

```bash
git clone https://github.com/Danpc11/eho.git && cd eho
pip install -r requirements.txt            # torch, numpy, scipy, pyyaml, pytest (h5py solo para PDEBench/The Well)
PYTHONPATH=. python3 -m pytest -q tests    # ~10 min en CPU; 2 pruebas solo corren con GPU
```

Con GPU: entorno aparte con `requirements-cuda.txt` (torch con CUDA 13.0; ver el encabezado del archivo).
`EHO_DEVICE` elige el dispositivo (`cpu`, `cuda:0`, …; por defecto la GPU si existe). Con los modelos y
datos sintéticos actuales la CPU es más rápida que una RTX A4000: los lotes son demasiado pequeños.

## Uso

### Línea de comandos

```bash
python -m eho dominios                                   # dominios disponibles
python -m eho config-ejemplo sangre -o configs/mi.yaml   # configuración con todos los valores por defecto
python -m eho entrenar configs/mi.yaml -o modelos/m.eho  # entrena el ensamble y lo calibra

# memoria bayesiana + certificado (regla compuesta) + centinela; --despliegue: archivo seguro para compartir
python -m eho memoria modelos/m.eho --permitir-pickle -o modelos/m_mb.eho --despliegue

python -m eho predecir modelos/m_mb.eho consulta.pt --contexto mediciones.pt --bayes   # predicción + aceptado
python -m eho vigilar  modelos/m_mb.eho pacientes.pt                                    # compatible / fuera de dominio
python -m eho info     modelos/m_mb.eho

python -m eho proponer   modelos/m.eho candidatos.pt --presupuesto 4 --permitir-pickle  # qué simular (o nada)
python -m eho incorporar modelos/m.eho simulados.pt -o modelos/m2.eho --permitir-pickle # aprender sin olvidar
```

Los archivos `.pt` son diccionarios de tensores con el formato de `eho/dominios/base.py`. `entrenar`
guarda un punto de control para seguir aprendiendo (formato pickle: solo archivos propios, de ahí
`--permitir-pickle`); `--despliegue` guarda un archivo seguro, sin datos de entrenamiento, que solo predice.

### Desde Python

```python
from eho import Gemelo

g = Gemelo.desde_config("configs/sangre.yaml").entrenar()
g.ajustar_memoria_bayesiana()                                  # memoria de escalares y campos
g.calibrar_bayes(senal="bayes+contexto", compuesto=True)       # certificado LTT con la compuerta del centinela
g.calibrar_centinela_bayes()                                   # centinela por paciente

r = g.predecir_bayes(consulta, contexto)   # contexto: 2-5 mediciones del MISMO paciente
r["escalares"], r["desviacion"], r["campos"], r["aceptado"], r["p_centinela_contexto"]
g.vigilar_bayes(pacientes)["estados"]      # "compatible" | "fuera_de_dominio" | "evidencia_insuficiente"
g.disenar_mediciones(candidatos, objetivo, n=2)   # qué medirle al paciente para reducir la incertidumbre
g.guardar("modelos/m.eho", modo="despliegue")
```

### Un dominio propio

```bash
python -m eho nuevo-dominio glucosa     # crea dominios_propios/glucosa.py y configs/glucosa.yaml
```

Un dominio es una clase con `generate(n_episodios, por_episodio, régimen, semilla)`. Con datos ya
existentes (DPD, HemoCell, mediciones) basta guardarlos como diccionario de tensores y apuntarlos en la
configuración (`datos_entrenamiento`, `datos_validacion`, `datos_calibracion`).

## Qué muestran los datos hasta ahora

Sintético, 10 agentes, 10 semillas por dominio (`RESULTADOS.md`, v0.10.4):

| | Sangre | Burgers | Advección-difusión |
|---|---|---|---|
| Error de escalares con 2 mediciones: base → colmena → **memoria con campos** | 1.00 → 0.72 → **0.15** | 1.83 → 0.87 → **0.67** | 1.53 → 0.76 → **0.71** |
| Cobertura certificada en lo conocido: colmena → memoria | 0.12 → **0.97** | 0.05 → **0.42** | 0 → 0.03 |
| Detección de cambio oculto (α = 0.1): centinela v0.8 → bayesiano | 0.40 → **0.98** | 0.50 → 0.60 | **1.00** → 0.81 |

- La memoria con campos observados es la mejor predicción en lo conocido en los tres dominios.
- Su certificado es válido y cubre mucho más que el de la colmena; fuera de dominio no protege, y para eso
  está la regla compuesta: en sangre baja el riesgo de una población mezclada de 0.07 a 0.01 (piloto).
- En los dominios de EDP casi no se puede certificar con la tolerancia propuesta. Con FNO como predictor
  base (`modelo.predictor: fno`), Burgers baja de 33 % a 13 % de fallos y certifica por primera vez (7 % de
  cobertura, piloto); advección-difusión no mejora con FNO ni con Transolver.

## Reproducir los experimentos

```bash
PYTHONPATH=. python3 experiments/exp_gemelo_bayes.py sangre 0       # una corrida (≈17 min con 4 hilos)
PYTHONPATH=. python3 experiments/exp_regla_compuesta.py sangre 100  # regla compuesta (semillas de piloto)
python3 experiments/rejilla.py --gpus 0,1,2,3 --hilos 4 --experimentos gemelo_bayes --semillas 0-9
python3 analisis/estadistica.py --dir corridas/v0.10.4
```

- Variables útiles: `EHO_AGENTES` (agentes del ensamble, 10 por defecto), `EHO_HILOS` (hilos de CPU por
  corrida), `EHO_RESULTADOS` (carpeta de salida), `EHO_DEVICE`.
- **Prerregistro** (`configs/preregistro.yaml`): semillas, riesgo, tolerancias y comparaciones se fijan
  antes de las corridas definitivas. `rejilla.py --definitivo` exige que esté confirmado y que el
  repositorio no tenga cambios pendientes; cada resultado guarda versión, commit y huella del prerregistro.

## Estructura

| Pieza | Archivo |
|---|---|
| Gemelo: entrenar, calibrar, predecir, memoria, vigilar, proponer, incorporar, guardar | `eho/gemelo.py` |
| Memoria bayesiana (escalares y campos), diseño de mediciones | `eho/memoria_bayes.py` |
| Certificado, centinela y regla compuesta de la memoria | `eho/sistema_bayes.py` |
| Learn-then-Test, colmena | `eho/colony.py` |
| Centinela v0.8, huella de los agentes | `eho/centinela.py` |
| Predictores base: EHO (rebanado, Hopfield, ecología) y FNO, DeepONet, Transolver, MLP | `eho/central.py`, `eho/hopfield.py`, `eho/ecology.py`, `eho/operadores.py` |
| Dominios (sangre, Burgers, advección-difusión, PDEBench, desde archivo) | `eho/dominios/` |
| Configuración, prerregistro, procedencia, guardado seguro | `eho/config.py`, `eho/preregistro.py`, `eho/procedencia.py`, `eho/persistencia.py` |
| Aprendizaje activo y regla de parada | `eho/active.py`, `eho/forrajeo.py` |
| Red microvascular, termodinámica, panel sanguíneo, inferencia inversa | `eho/network.py`, `eho/thermo.py`, `eho/panel.py`, `eho/inference.py` |
| Línea de comandos | `eho/__main__.py` |
| Experimentos, rejilla, estadística | `experiments/`, `analisis/estadistica.py` |

## Limitaciones

- **Solo datos sintéticos.** Ningún dato real todavía (simulaciones DPD, tablas publicadas, PhysioNet).
- La memoria es lineal-gaussiana sobre rasgos aprendidos: su incertidumbre es optimista fuera de dominio
  (de ahí el centinela y la regla compuesta).
- La garantía de abstención vale solo para pacientes como los de calibración, con el protocolo calibrado.
- La dinámica de abejas de la colmena y la memoria plasmodial no mejoran a sus líneas base simples; el
  núcleo de Hopfield no mejora la exactitud frente a atención convencional.
- El guardado para seguir aprendiendo es pickle: solo archivos propios. No hay garantía de privacidad
  clínica para modelos entrenados con datos de pacientes.

## Documentación

| Archivo | Contenido |
|---|---|
| `docs/TEORIA.md` | La matemática del sistema y qué está demostrado, medido o abierto |
| `CHANGELOG.md` | Qué cambió en cada versión, desde la v0.1 |
| `RESULTADOS.md` | Todas las tablas de resultados, de la más reciente a la más antigua |
| `docs/AUDITORIA_v0.10.md` | Qué falta, por prioridad, y qué decisiones del autor siguen abiertas |
| `docs/AUDITORIA_EXTERNA_*.md` | Auditorías externas y sus respuestas |
| `configs/preregistro.yaml` | Análisis prerregistrado (sin confirmar) |

Licencia y forma de citar: pendientes (decisión del autor).
