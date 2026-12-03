# Auditoría de la v0.10.0: qué falta (2 de diciembre de 2026)

Entorno de la auditoría: instalación nueva (Python 3.13, PyTorch 2.15, CPU, 2 hilos), a partir del zip
entregado de la v0.10.0. Las 139 pruebas de la v0.10.0 pasan también en este entorno. Versión que
responde: v0.10.1 (145 pruebas; 6 nuevas en `tests/test_v0101.py`).

## 1. Defectos encontrados y corregidos en la v0.10.1

| # | Defecto | Cómo se comprobó | Corrección |
|---|---|---|---|
| 1 | **`RESULTADOS.md` había perdido todo su historial.** El script que añadía cada versión truncaba el archivo antes de leerlo. Desde la v0.9.5 cada zip solo traía la sección de su versión (48, 69, 34 y 67 líneas, frente a 1,005 en la v0.9.4) | Comparando el archivo en los siete zips entregados | Reconstruido sin pérdida a partir de los zips (1,223 líneas, de la v0.1 a la v0.10). Prueba que comprueba que están todas las versiones |
| 2 | **Ganancia medida: los casos apartados como referencia eran siempre los de identificador más alto.** En `exp_presupuesto.py` los casos nuevos tienen los identificadores más altos: la regla les quitaba al aprendizaje justo los casos nuevos | Ejecución: de un lote 0-7 apartaba siempre 6 y 7 | Se eligen al azar con semilla |
| 3 | **Ganancia medida: la primera ronda no veía lo nuevo.** La referencia inicial era solo la validación (regímenes conocidos); lo apartado entraba para la ronda siguiente | Lectura del código y ejecución | Lo apartado entra a la referencia antes de medir: "antes" y "después" se evalúan sobre los mismos casos, incluidos los de la ronda |
| 4 | `predecir_bayes` aceptaba mediciones de otro paciente y muestras repetidas entre consulta y contexto (`predecir` las rechaza desde la v0.9.7) | Ejecución | Una sola validación compartida |
| 5 | La memoria bayesiana no se guardaba: tras `guardar` y `cargar` había que reajustarla | Ejecución, en los dos formatos | Se guarda en el punto de control y en el archivo de despliegue seguro; predice igual tras cargar |
| 6 | **El prerregistro no impedía nada**: solo un experimento guardaba su huella, y la rejilla ni lo consultaba | Búsqueda en el código | `EHO_DEFINITIVO=1` y `rejilla.py --definitivo` exigen prerregistro confirmado y repositorio sin cambios pendientes |
| 7 | **La rejilla del clúster cubría 3 de los 8 experimentos vigentes**, no corría la reserva agotada, entrenaba sangre con tasa constante y no avisaba si un trabajo fallaba | Lectura | Cubre 8 experimentos, sangre con coseno, y termina con error si algo falló |
| 8 | **La rejilla se saltaba semillas.** Se salta los trabajos que ya tienen JSON, y `results/` viene con resultados de versiones anteriores (semillas 0-2): en el clúster habría mezclado resultados viejos y nuevos | Lectura | Cada campaña escribe en su carpeta (`corridas/v<versión>/`); `estadistica.py --dir` |
| 9 | Los resultados no decían con qué código se produjeron | Inspección de los JSON | `eho/procedencia.py`: versión, commit, prerregistro, PyTorch, dispositivo y fecha en cada JSON |

## 2. Hallazgo de método que NO se corrigió: las tolerancias prerregistradas

Con las tolerancias que propuse en `configs/preregistro.yaml`, se midió cuántas predicciones fallan
(semilla 0, 60 pacientes de regímenes conocidos y de uno intermedio):

| Dominio | Tolerancia propuesta | Predicciones que fallan | Qué pasa con el certificado (riesgo 0.1, 90 pacientes de calibración) |
|---|---|---|---|
| Sangre | 10 % en viscosidad; 0.05 en la capa libre | **0.8 %** | Se certifica aceptando el 100 %: no hay nada de qué abstenerse |
| Burgers | 0.50 y 0.50 | 10.3 % | **No se certifica nada**, ni con riesgo 0.2 (la señal elegida con la referencia fue el clasificador) |
| Advección-difusión | 0.25 y 0.25 | sin medir | La corrida se cortó por tiempo |

- **En sangre casi nada falla**: con 10 % de tolerancia en viscosidad el certificado se obtiene aceptando
  todo. La abstención queda sin nada que hacer y el experimento no prueba nada.
- La causa es doble: la tolerancia es holgada y la población de prueba no incluye pacientes fuera de
  dominio. Hay que decidir (y prerregistrar) las dos cosas: una tolerancia con sentido clínico, y una
  población de prueba con cambio (policitemia; ley de Pries) en una proporción declarada.
- **En Burgers falta potencia**: con 90 pacientes de calibración no se puede certificar un riesgo de 0.1
  cuando falla el 10 % de las predicciones (hacen falta 22 aceptados seguidos sin fallo, o varios cientos
  de pacientes si hay fallos). El tamaño de calibración no estaba en el prerregistro y tiene que estar.
- Por eso el prerregistro sigue con `confirmado: false`. Se añadió al archivo un bloque `por_decidir` con
  estas tres cosas: tolerancia de sangre, población de prueba y pacientes de calibración.

## 3. Regla de parada tras la corrección (Burgers, reserva agotada en la ronda 2, semilla 0)

Error del ensamble en lo nuevo según las simulaciones usadas:

| Simulaciones | 4 | 8 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|
| Valor codicioso (nunca para) | 0.741 | 0.602 | 0.518 | 0.549 | 0.468 | 0.644 |
| Colmena con ganancia medida (v0.10.1) | 0.842 | 0.651 | 0.572 | 0.604 | 0.520 | 0.621 |

- **Con la referencia corregida, la regla ya no para: gastó las 24 simulaciones.** En la v0.10.0 paraba
  a las 12, "justo cuando se agotaban los casos nuevos". Ese resultado lo producían los defectos 2 y 3
  (referencia sesgada y ciega en la primera ronda), no la regla. Queda retirado.
- La causa de fondo: el riesgo tras reajustar oscila entre rondas (0.47 a 0.64 con las mismas reglas) más
  de lo que vale la ganancia que se quiere medir. Una ronda "gana" o "pierde" por ruido del reajuste.
- La curva del codicioso tampoco es monótona: con 24 simulaciones el error es peor que con 12. Seguir
  incorporando casos conocidos empeora lo nuevo (olvido). Eso es un problema del aprendizaje continuo,
  no de la regla de parada, y hay que medirlo aparte.
- Qué haría falta: estimar el ruido del reajuste (repetirlo con varias semillas o con remuestreo de la
  referencia) y contar una ronda como útil solo si la ganancia lo supera; y una referencia mayor que 1 o
  2 casos por ronda. La regla por sorpresa (v0.9) sigue siendo la única con evidencia de ahorro, de 2
  semillas por dominio.
- Una semilla, un dominio.

## 4. Estado de las cinco afirmaciones del plan del artículo

| Afirmación del plan (25 de noviembre) | Qué dicen hoy los datos (sintéticos, 1-3 semillas) | Estado |
|---|---|---|
| 1. Con 2-5 mediciones, la memoria iguala al ajuste fino | La memoria de tres partes empata con el ajuste fino en sangre solo con decaimiento coseno. La memoria bayesiana (v0.10) reduce más el error, pero no se ha comparado con el ajuste fino en el mismo protocolo | Abierta; falta la comparación |
| 2. La memoria plasmodial detecta lo nuevo mejor que la incertidumbre clásica | Falso: un kNN o Mahalanobis en el mismo espacio la igualan. Lo que sí funciona es el centinela para cambios ocultos (AUROC 0.93 en Burgers, 0.80 en sangre, con poca potencia en sangre) | Reformular: el centinela, no la memoria plasmodial |
| 3. La colmena llega al error del azar con la mitad de simulaciones y sabe parar | La colmena elige lo mismo que la regla codiciosa. La regla de parada ahorra un tercio o la mitad cuando la reserva se agota (1-2 semillas por dominio) | Reformular: la regla de parada, no la colmena |
| 4. La colmena rechaza lo fuera de distribución con cobertura alta | La dinámica de abejas no mejora ni la predicción ni la abstención frente a la media y a la desviación entre agentes. El certificado funciona, pero ver el punto 2 | Reformular: ensamble con abstención certificada |
| 5. El mismo núcleo funciona en otro dominio real | Solo dominios sintéticos propios (Burgers, advección-difusión). Ningún dato externo | Sin evidencia |

La tesis y el título del plan ("Brainless memory and collective decisions…") ya no corresponden a lo que
los datos sostienen. El plan, las figuras y el resumen hay que reescribirlos.

## 5. Qué falta, por prioridad

**Bloquea el envío (sin esto no hay artículo):**
1. **Datos reales.** No hay ninguno: Mirheo sin instalar y sin scripts de barrido; el lector de PDEBench
   y el conversor de The Well nunca se probaron con un archivo real; las tablas de viscosidad publicadas
   no se han extraído; MIMIC sin empezar.
2. **Líneas base de operador.** FNO, DeepONet y Transolver no están implementados; tampoco MAML ni MC
   dropout. Falta la ablación del núcleo de Hopfield frente a atención convencional y la tabla de ocho
   modelos que pidió el evaluador.
3. **Estadística.** Ningún experimento pasa de 3 semillas. `no_inferioridad()` existe pero ningún análisis
   la llama. `estadistica.py` no resume abstención, memoria bayesiana, predicción colectiva ni eficiencia.
4. **Resultados citables: ninguno todavía.** Todo lo anterior a la v0.9.4 está invalidado (métrica de
   agentes en vez de ensamble, semillas compartidas, calibraciones corregidas después) y lo posterior es de
   1-2 semillas. Hay que regenerar todo con la rejilla.

**Necesario para sostener las afirmaciones:**
5. Memoria bayesiana frente a ajuste fino afinado y árbitro, mismo protocolo. Integrarla en el certificado
   y en el centinela (hoy es un predictor aparte), y extenderla a los campos (solo predice escalares).
6. Adquisición de simulaciones orientada a objetivo y multifidelidad: no implementadas. Hoy se decide qué
   medir a un paciente, no qué simulación correr.
7. Los siete escenarios de parada del evaluador (novedad intermitente, ruido, costos heterogéneos…): solo
   se probó la reserva que se agota.
8. Potencia del centinela en sangre (alarma en el 23 % de los cambios), frente a CUSUM a igual tasa de
   falsas alarmas: herramientas listas, corridas sin hacer.
9. Red microvascular: unidades SI, cizalla local en `exp_red_inversa.py`, gradiente de extremo a extremo.

**Para publicar el repositorio:**
10. Licencia y `CITATION.cff` (decisión del autor); integración continua; archivo de entorno fijado;
    README reescrito (hoy describe la colmena como el predictor y acumula notas de versión) y en inglés.
11. Las 2 pruebas de GPU nunca se han ejecutado: todo se desarrolló en CPU.
12. El punto de control para reanudar sigue siendo pickle; la privacidad clínica no está validada.

## 6. Lo que sí está sólido

- Batería de 145 pruebas reproducible en un entorno distinto del de desarrollo.
- Contratos estadísticos de la abstención (calibración independiente, protocolo, huella del modelo).
- Red microvascular con contrato físico completo.
- Formato de despliegue seguro. Ejemplo rápido y línea de comandos funcionando.

## 7. Actualización de la v0.10.2 (mismo día)

- **Punto 2 (líneas base), atendido en parte.** FNO, DeepONet, Transolver y MLP por punto están en
  `eho/operadores.py`, y la ablación del núcleo de Hopfield en `EHOCentral(core=...)`. Faltan MAML, MC
  dropout y los códigos oficiales con sus hiperparámetros.
- **Punto 3 (estadística), atendido en parte.** `estadistica.py` resume ya todos los experimentos de la
  rejilla y aplica la prueba de no inferioridad con el margen prerregistrado. Siguen faltando las semillas.
- **Resultado (3 semillas, sintético; `RESULTADOS.md`):** el EHO no gana en exactitud. FNO es muy
  superior en campos sobre malla; el ajuste fino de DeepONet y Transolver gana en escalares de sangre con
  k = 5; el núcleo de Hopfield no se distingue de la atención convencional. La memoria no adapta los campos.
- **Consecuencia para el plan del artículo:** una afirmación de exactitud frente a operadores neuronales
  no se sostiene. Lo defendible es el sistema alrededor del predictor: adaptación sin gradiente, abstención
  certificada, centinela y regla de parada. Esos componentes no dependen del núcleo y podrían montarse
  sobre un FNO o un Transolver; conviene probarlo antes de decidir la tesis.
- **Trabajo nuevo que sale de aquí:** (a) que la memoria adapte también los campos; (b) probar la memoria
  bayesiana y la abstención sobre un FNO y un Transolver como predictor base; (c) decidir si el núcleo de
  Hopfield se conserva por su propiedad de energía o se sustituye.

## 8. Actualización de la v0.10.3 (mismo día)

- Hechos los puntos (a) y (b) de la sección 7: la memoria adapta los campos y se probó sobre FNO,
  Transolver y DeepONet. Resultado en `RESULTADOS.md`: la memoria bayesiana no depende del predictor y
  mejora a la adaptación propia de cada uno (escalares: 42 de 42 comparaciones pareadas; campos: 13 de 14
  pares de predictor y dominio; la excepción es el ajuste fino de FNO en advección-difusión).
- **Tesis que los datos sostienen hoy:** una capa de memoria bayesiana de bajo rango que personaliza
  cualquier operador neuronal con 2 a 5 mediciones, sin gradiente y con incertidumbre. El núcleo de
  Hopfield y la ecología de expertos no son necesarios para ese resultado.
- **Punto (c), decisión del autor:** conservar el EHO como uno de los predictores base (y el núcleo de
  Hopfield por su propiedad de energía) o reorientar el artículo a la capa de memoria.
- **Falta:** integrar la memoria de campos en `Gemelo` (certificado, centinela, guardado); probarla con
  ensamble; ajuste fino con rejilla mayor; abstención con una población que tenga fallos (tolerancias y
  pacientes fuera de dominio, que siguen por decidir); 10 semillas; datos reales.

## 9. Actualización de la v0.10.4 (3 de diciembre de 2026)

- **Decisión del autor (punto c de la sección 7): el artículo se reorienta a la capa de memoria
  bayesiana.** El EHO queda como un predictor base más.
- Hecho lo que faltaba de la sección 8: la memoria de campos está integrada en `Gemelo` con certificado
  LTT propio, centinela propio y guardado en los dos formatos (`eho/sistema_bayes.py`), y probada sobre el
  ensamble (10 agentes) con 10 semillas por dominio. Resultados en `RESULTADOS.md`, sección v0.10.4.
- Lo que sostienen los datos (sintéticos): la memoria con campos observados es la mejor predicción en lo
  conocido; su certificado es válido en lo conocido y cubre mucho más que el de la colmena; su centinela
  es muy superior en sangre y peor que el de la v0.8 ante cambios visibles en los dominios de EDP.
- Comprobado que la tasa de falsas alarmas de los centinelas es α en promedio sobre calibraciones;
  con una sola calibración de 120 pacientes puede quedar entre 0.05 y 0.16 (ahora se calibra con 300).
- Entorno con CUDA (`requirements-cuda.txt`); las 2 pruebas de GPU pasan por primera vez (178 en total en
  ese entorno). En GPU estos experimentos son más lentos que en CPU.

**Sigue bloqueando:**
1. Tolerancia, riesgo y población de prueba del prerregistro (`por_decidir`). Con la tolerancia actual,
   en sangre no falla nada (abstención trivial) y en advección-difusión falla el 23 % (nada se certifica).
2. Regla compuesta centinela + certificado, calibrada como un todo: es lo único que protegería fuera de
   dominio.
3. Datos reales. Candidatos locales (acuerdo de uso de PhysioNet, no versionar): GE-75, perfusión cerebral
   en diabetes (≈ 90 sujetos, presión y flujo cerebral por maniobra), y MIMIC-IV 3.1 como covariables
   (hematocrito, fibrinógeno, HbA1c).
4. Comparación con el ajuste fino en el mismo protocolo (afirmación 1 del plan), ahora con 10 semillas.

**Punto 10 (publicar el repositorio), avance del 3 de diciembre:** README reescrito (qué es, para qué
sirve, uso y estado; sin notas de versión acumuladas), `CHANGELOG.md` completo desde la v0.1,
`docs/TEORIA.md`, entorno fijado (`requirements-cuda.txt`) y línea de comandos revisada de punta a punta
(`tests/test_cli.py`). Siguen pendientes: licencia y `CITATION.cff` (decisión del autor), integración
continua y versión en inglés del README.
