# Cambios

Historial de versiones del repositorio, de la más reciente a la más antigua. Cada entrada dice qué cambió
en el código; las cifras y su interpretación están en `RESULTADOS.md`, y lo que falta en
`docs/AUDITORIA_v0.10.md`. Fechas de 2026.

## v0.10.4 (3 de diciembre de 2026): la memoria bayesiana como sistema dentro de Gemelo
Decisión del autor: el artículo se reorienta a la capa de memoria bayesiana; el EHO queda como un predictor base más.
- `eho/sistema_bayes.py`: `CertificadoBayes` (LTT con la incertidumbre de la posterior como señal; opción `bayes+ensamble` que suma el desacuerdo entre agentes) y `CentinelaBayes` (p-valor conformal por paciente de la sorpresa estandarizada con la predictiva posterior). Ambos ligados a la huella de agentes y memoria.
- `Gemelo.ajustar_memoria_bayesiana(campos=None)`: memoria de campos por defecto si el dominio tiene campos. `predecir_bayes` devuelve campos, su desviación, la dispersión entre agentes y `aceptado`.
- `Gemelo.calibrar_bayes`, `calibrar_centinela_bayes`, `vigilar_bayes`. Se guardan en los dos formatos (el seguro, sin pickle).
- `experiments/exp_gemelo_bayes.py` (10 agentes por defecto, `EHO_AGENTES`, `EHO_HILOS`) y entrada `gemelo_bayes` en la rejilla.
- Regla compuesta centinela + certificado: `CentinelaContexto` (sorpresa de las k mediciones de contexto entre sí, dejando una fuera; escalares y campos) y `calibrar_bayes(compuesto=True)`; el umbral LTT se certifica con la decisión compuesta. `experiments/exp_regla_compuesta.py` y piloto (semillas 100-102) en `RESULTADOS.md`.
- `configs/preregistro.yaml`: tolerancias propuestas con un criterio único (0.25 × DE poblacional, con piso de medición), población de prueba 60/20/20 y tamaños de calibración. Sigue sin confirmar.
- Señal `bayes+contexto` (y `bayes+ensamble+contexto`): varianza predictiva inflada por la sorpresa del contexto (razón de Birge); `predecir_bayes` entrega la desviación inflada y `sorpresa_contexto`. Segundo piloto con AUROC de fallos en `RESULTADOS.md`.
- Línea de comandos: `memoria` (memoria bayesiana, certificado y centinela), `vigilar` (estado de cada paciente), `predecir --bayes`; `entrenar --despliegue` (la opción se anunciaba pero no existía); los errores se muestran en una línea en vez de un traceback (`EHO_DEBUG=1` para el detalle). Prueba de punta a punta en `tests/test_cli.py`.
- Documentación: README reescrito (qué es, para qué sirve, cómo se usa); `docs/TEORIA.md` con la matemática de todo el sistema; este historial completo desde la v0.1.
- Predictor base seleccionable: `modelo.predictor: eho | fno | deeponet | transolver | mlp_por_punto` (y `modelo.predictor_kwargs`). `Gemelo.entrenar` arma el ensamble con operadores de `eho/operadores.py` (semilla y bootstrap por agente); memoria bayesiana, certificado, centinela, colmena LTT y guardado seguro funcionan igual. `proponer` e `incorporar` siguen siendo solo del EHO y lo dicen con un error claro. `EHO_PREDICTOR` en `experiments/exp_regla_compuesta.py`; piloto con FNO en `RESULTADOS.md`.
- 14 pruebas nuevas (183 en total).
- Comprobado: la tasa de falsas alarmas de los dos centinelas es α en promedio sobre calibraciones (300 particiones al azar: 0.099-0.103 con α = 0.1), pero con 120 pacientes una sola calibración puede dar 0.05-0.16. El experimento calibra con 300.

## v0.10.3 (2 de diciembre de 2026): memoria bayesiana de campos sobre cualquier predictor
Ver la sección v0.10.3 de `RESULTADOS.md`.
- `MemoriaBayesianaCampos`, `fit_memoria_bayes_campos`, `predecir_bayes_campos`: los campos entran como observación y como predicción, con el mismo estado latente y posterior cerrada; verosimilitud de campos atemperada (τ aprendida).
- `representations()` en todos los operadores y `tokens` en `EHOCentral.representations`: la memoria se monta sobre cualquier predictor que exponga rasgos.
- `experiments/exp_sistema_sobre_predictor.py` y entrada `sistema` en la rejilla; tabla en `analisis/estadistica.py`.
- 10 pruebas nuevas (169 en total).
- Sin integrar todavía en `Gemelo` (`predecir_bayes` sigue siendo solo de escalares y sobre agentes EHO).

## v0.10.2 (2 de diciembre de 2026): líneas base de operador, ablación del núcleo y estadística
Ver la sección v0.10.2 de `RESULTADOS.md`.
- `eho/operadores.py`: FNO, DeepONet, Transolver y MLP por punto con la interfaz del EHO; `fit_operador`, `crear_operador`.
- Núcleo seleccionable: `EHOCentral(core=...)` y `modelo.nucleo: hopfield | atencion | atencion_compartida | ninguno`; se conserva al guardar y cargar.
- `Dominio.malla_regular` (verdadero en edp1d, burgers1d y pdebench1d): FNO lo exige.
- `experiments/exp_lineas_base.py` (nueve modelos, k = 0, 2 y 5) y entrada `lineas_base` en la rejilla.
- `analisis/estadistica.py`: tablas de líneas base, memoria bayesiana, abstención, predicción colectiva y eficiencia; la prueba de no inferioridad se aplica con el margen del prerregistro. Corregido: el resumen abortaba con corridas de parada antiguas.
- 14 pruebas nuevas (159 en total).

## v0.10.1 (2 de diciembre de 2026): auditoría propia de la v0.10.0
Ver `docs/AUDITORIA_v0.10.md`.
- `RESULTADOS.md` recuperado: se había truncado en cada versión desde la v0.9.5 (error del script que lo actualizaba).
- Ganancia medida: los casos apartados se eligen al azar y cuentan desde la ronda en que llegan.
- `predecir_bayes` valida paciente y muestras como `predecir`; la memoria bayesiana se guarda con el modelo.
- `eho/procedencia.py`: cada resultado guarda versión, commit, prerregistro y entorno; `EHO_DEFINITIVO=1` exige prerregistro confirmado y git limpio.
- `experiments/rejilla.py`: cubre 8 experimentos, escribe en una carpeta por campaña (`corridas/v<versión>/`), sangre con coseno, `--definitivo`, y avisa de trabajos fallidos. `analisis/estadistica.py --dir`.

## v0.10.0 (27 de noviembre de 2026): memoria bayesiana, diseño de mediciones, ganancia medida, prerregistro
Ver `docs/v0.10_MEMORIA_BAYESIANA_Y_PRERREGISTRO.md`.
- `eho/memoria_bayes.py`: memoria bayesiana de bajo rango con posterior cerrada; `Gemelo.ajustar_memoria_bayesiana`, `predecir_bayes`.
- `Gemelo.disenar_mediciones`: qué medir a un paciente (orientado al objetivo, D-óptimo), con costo.
- `activo.ganancia: medida`: la regla de parada usa el riesgo antes y después en una referencia apartada.
- `configs/preregistro.yaml` y `eho/preregistro.py`; `colmena.tolerancia_absoluta`.
- `experiments/exp_memoria_bayes.py`; estrategia `colmena_medida` en `exp_presupuesto.py`.

## v0.9.7 (27 de noviembre de 2026): cuarta auditoría externa
Ver `docs/AUDITORIA_EXTERNA_v0.9.6.md`.
- Una sola función de decisión certificada (`_certificar`) y una sola de inspección (`context_inspection`).
- Certificado descrito, ligado a la huella del modelo y con δ conjunta; consulta y contexto del mismo paciente.
- Auditoría de particiones con lo incorporado; reserva de presupuesto antes de simular; costos validados; identificadores de ejecución; metadatos aparte.
- Red: convergencia de H, caudal y viscosidad; viscosidad positiva; disipación no negativa; unidades de la cizalla.
- `no_inferioridad` con emparejamiento real e intervalo t; pickle desactivado por defecto; huella de integridad del archivo.
- Centinela: tres estados y umbral a igual tasa de falsas alarmas. Hopfield: modo `armijo`. Rejilla LTT con respaldo.

## v0.9.6 (27 de noviembre de 2026): errores que persistían
Ver `docs/PENDIENTES_v0.9.6.md`.
- Formato de despliegue seguro (sin pickle); `cargar(permitir_pickle=False)`.
- Un certificado LTT por protocolo de contexto (`colmena.protocolos`); rejilla LTT informada por la referencia.
- Identificador único y manifiesto por simulación; no se puede incorporar dos veces la misma.
- Red: componentes desconectados. Hopfield: `energy_trace`. Centinela: CUSUM. Estadística: no inferioridad.
- `exp_abstencion.py` con frontera riesgo-cobertura.

## v0.9.5 (27 de noviembre de 2026): tercera auditoría externa y auditoría propia
Ver `docs/AUDITORIA_EXTERNA_v0.9.4.md`.
- Red: nodos de frontera con paso de flujo, `valida` con todas las comprobaciones físicas, gradiente del vaso padre, cizalla local acoplada.
- Centinela: huella SHA-256 del estado completo y del protocolo.
- Datos: huellas invariantes al orden y por muestra; auditoría de procedencia obligatoria; carga sin pickle.
- LTT ligado al protocolo de contexto; contexto de un solo paciente.
- Presupuesto en condiciones, ejecuciones y costo; `incorporar()` transaccional y con validación de conjuntos.
- Despliegue sin datos de validación; línea de comandos corregida (rota en v0.9.4).
- `experiments/exp_abstencion.py`: comparación de señales de abstención con la misma certificación.

## v0.9.4 (27 de noviembre de 2026): segunda auditoría externa
Ver `docs/AUDITORIA_EXTERNA_v0.9.3.md`. 21 hallazgos confirmados; 18 corregidos, 3 parciales. 97 pruebas.
- Colmena: el predictor calibrado devolvía siempre la media; ahora `colmena.prediccion` (media | ponderada | ganador). La media sigue por defecto porque el ganador da +5 % de error.
- LTT: sin certificado se rechaza todo; `ltt_threshold` exige rejilla; la rama antigua es `heuristic_threshold`.
- Calibración caducada: nada se marca como aceptado; se invalida antes de modificar los modelos.
- Inferencia determinista: el apoyo ya no depende del orden de las consultas.
- Persistencia: `guardar(modo="reanudar" | "despliegue")`; la campaña reanudada es idéntica a la continua.
- Presupuesto global en todos los modos; `mvt` exige `usar_error`; conteo de ejecuciones por simulador.
- Centinela: s0 con referencia aparte, protocolo de sondeo fijo, huella de los agentes.
- Red: flujo propagado independiente, residuo constitutivo, bandera `valida`, validaciones, gradientes correctos.
- `evaluar_colectivo()`; arquitecturas relativas a la configuración; ecología congelable; claves faltantes; huellas de datos y semillas separadas.

## v0.9.3 (27 de noviembre de 2026): respuesta a la auditoría externa
Ver `docs/AUDITORIA_EXTERNA_v0.9.2.md`. 13 hallazgos confirmados; 11 corregidos y 2 con arreglo parcial.
83 pruebas (12 nuevas en `tests/test_v093.py`).
- Regla de parada: para con ganancia cero; invariante al orden del lote; entradas validadas.
- Abstención: recalibración tras `incorporar()`; LTT con calibración independiente obligatoria y rejilla predefinida.
- Centinela: se retira la garantía secuencial; queda la garantía marginal por paciente.
- Gemelo: `presupuesto=0` respetado y tope global; estado de campaña en el archivo; campos con los pesos de la decisión escalar.
- Red microvascular: separación de fases conservativa y acotada; indicadores de convergencia; tolerancia realista.
- Ecología: conjunto de evolución separado de la validación.
- `load_flexible`: sin descartes silenciosos.

## v0.9.2 (26 de noviembre): alarma por paciente y regla de parada en sangre
- Centinela: p-valor conformal POR PACIENTE (sorpresa media frente a pacientes de calibración), con garantía P(alarma | conocido) ≤ α. La martingala por muestra queda como puntuación sin garantía.
- Regla de parada probada en sangre.

## v0.9.1 (26 de noviembre): sangre con decaimiento coseno
- Las corridas de sangre se repiten con tasa de aprendizaje con decaimiento coseno (`entrenamiento.tasa: coseno`).

## v0.9 (26 de noviembre): auditoría de eficiencia
- `compact()`: −72 % de parámetros sin perder exactitud. Centinela en un solo paso por agente.
- Regla de parada calibrada (percentil 90 del error de lo conocido), árbitro entre tres predictores, curvas de aprendizaje (`exp_eficiencia.py`, `exp_estabilidad.py`).

## v0.8.1 (25 de noviembre): lo que se pudo resolver sin el clúster
- Correcciones y experimentos cortos en CPU previos a las corridas largas.

## v0.8 (26 de noviembre): mecanismos biológicos con modelo matemático
- `forrajeo.py`: regla de parada por teorema del valor marginal con tiempo de rendición.
- `centinela.py`: sorpresa normalizada ACh/NE, martingala conformal y sondeo activo.
- `mezcla.py`: árbitro rápido-lento. Sucesión ecológica y diagnóstico de Chesson.

## v0.7 (26 de noviembre): auditoría para *Nature Computational Science*
- La memoria plasmodial guarda la posición sin contexto de cada nodo (la novedad comparaba espacios distintos) y se reconstruye con el codificador final.
- Novedad por resistencia efectiva de Kirchhoff (`modelo.novedad: resistencia`).
- Abstención con garantía de muestra finita: `colmena.calibracion: ltt` (Learn-then-Test).
- `modelo.ecologia: false` (ablación); `baselines.py` con 9 detectores de novedad, 5 estrategias de qué simular y ajuste fino afinado.
- Dominio Burgers 1D con resolvedor pseudoespectral (validado contra Cole-Hopf, error 1e-8); ley de Pries como tercer modelo de sangre; lector de PDEBench 1D; dominio desde archivo; conversor de The Well (sin probar con un archivo real).
- Experimentos del artículo (`exp_novedad.py`, `exp_presupuesto.py`, `exp_pocos_ejemplos.py`), rejilla de 10 semillas y `analisis/estadistica.py`.

## v0.6 (25 de noviembre): fábrica de modelos
- Configuración declarativa (`eho/config.py`, `configs/*.yaml`), registro de dominios, plantilla de dominio nuevo.
- `Gemelo`: construir, entrenar, calibrar, predecir, proponer, incorporar, guardar y cargar. Línea de comandos `python -m eho`.
- La colmena decide también cuándo dejar de proponer simulaciones.

## v0.5 (25 de noviembre): colmena más robusta, menos olvido y policitemia
- Colmena más estable, aprendizaje continuo con menos olvido; población con policitemia (cambio visible).

## v0.4 (25 de noviembre): qué simular después
- `NoveltyValue` (`eho/active.py`): valor absoluto en [0, 1] por agente; `colony_select(..., normalize=False)` elige o se abstiene si nada vale la pena.

## v0.3 (25 de noviembre): memoria por episodio y colmena calibrada
- Memoria indexada por episodio; `ColonyPredictor` calibra el quórum para una cobertura objetivo con la inspección del sitio como confianza; colmenas diversas (`eho/hive.py`: datos, simulador, arquitectura y memoria distintos).

## v0.2 (25 de noviembre): marco general
- Tres módulos independientes del dominio: central de IA (`eho/central.py`), memoria (`eho/memory/`: episódica, neuronal de largo plazo, plasmodial) y colmena (`eho/colony.py`).
- Dominios como clases (`eho/dominios/`): `Sangre` y `AdveccionDifusion1D`.

## v0.1 (24 de noviembre): EcoHopfield Operator para sangre
- Rebanado físico, núcleo de Hopfield con energía, ecología de expertos Lotka-Volterra, cierre termodinámico, red microvascular con ley de Pries, inferencia inversa por flow matching, panel sanguíneo, aprendizaje activo, datos sintéticos y lector de LAMMPS/DPD.
- Cuatro decisiones que cambiaron frente al documento de diseño, por evidencia:
  1. Curva de flujo monótona en vez de red convexa (la red convexa daba viscosidades iniciales absurdas); ψ = ∫τ sigue siendo convexa.
  2. Nicho de cada experto solo por afinidad, la abundancia solo en la mezcla (si no, exclusión competitiva).
  3. Representaciones centradas para el nicho (sin centrar sobrevivía una sola especie).
  4. La corrección de la memoria se escribe al final del entrenamiento, no durante (guardaba claves obsoletas).
