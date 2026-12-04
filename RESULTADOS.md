# Piloto v0.10.4 (3): otro predictor base (FNO y Transolver) en los dominios de EDP

Pregunta: ¿se vuelve certificable la abstención en los dominios de EDP con un predictor base más exacto, sin
aflojar la tolerancia (0.25 × DE)? Mismo experimento que el piloto 2 (`exp_regla_compuesta.py`, semillas
100-102, 10 agentes, 400 pacientes de calibración), con `modelo.predictor` = fno o transolver en vez del EHO
(`EHO_PREDICTOR`). Archivos: `results/compuesta_{dominio}_{predictor}_s*.json` (fno40: 40 épocas). Medias de
3 semillas; "con." = pacientes conocidos (la población de la garantía).

| Dominio, predictor (épocas) | Fallan sin abstención (con.) | AUROC de fallo, memoria (con. / mezcla) | AUROC, memoria + contexto (con. / mezcla) | Cobertura certificada (con.), mejor decisión | Riesgo observado |
|---|---|---|---|---|---|
| Burgers, EHO (20) | 0.33 | 0.74 / 0.63 | 0.74 / 0.70 | 0 | - |
| **Burgers, FNO (20)** | **0.13** | **0.81** / 0.70 | **0.82 / 0.89** | 0.07-0.08 (compuesta, + contexto) | 0.08-0.10 |
| Burgers, FNO (40) | 0.19 | 0.64 / 0.63 | 0.63 / 0.87 | 0 | - |
| Adv.-dif., EHO (20) | 0.31 | 0.73 / 0.72 | 0.67 / 0.76 | 0.03 (+ desacuerdo, 1 semilla) | 0.20 |
| Adv.-dif., FNO (20) | 0.36 | 0.76 / 0.73 | 0.73 / 0.84 | 0 | - |
| Adv.-dif., Transolver (20) | 0.28 | 0.66 / 0.69 | 0.64 / 0.79 | 0.10 (memoria y compuesta; 1 semilla) | 0.21-0.29 |

Qué dice:
1. **Burgers con FNO: primera abstención certificada en un dominio de EDP.** Los fallos de los conocidos bajan
   de un tercio a 13 %, el AUROC sube a 0.81-0.82 y el certificado acepta 7-8 % de los conocidos con riesgo
   observado 0.08-0.10. Poco, porque la tasa base de fallo (13 %) sigue por encima del riesgo pedido (10 %):
   hace falta ordenar casi perfecto para certificar mucho.
2. **Más épocas empeoran** (FNO 40: 19 % de fallos, sin certificado): sobreajuste con 40 episodios por
   régimen. El número de épocas debería fijarse con validación, no a mano.
3. **Advección-difusión no mejora con ningún predictor** (28-36 % de fallos). El experimento no guarda el
   error por salida; antes de confirmar el prerregistro hay que ver cuál de las dos tolerancias (0.044 y
   0.18) es la que se rompe.
4. **Advertencia**: con Transolver, en la semilla 101 el certificado aceptó 109 de 400 de calibración (5.5 %
   de fallos) y en prueba falló 4 de 14 aceptados (0.29). Con p = 0.1, P(≥ 4 de 14) ≈ 0.04: compatible con
   el azar (la garantía permite fallar con probabilidad δ = 0.1), pero hay que vigilarlo con más semillas.
5. La sorpresa del contexto sigue siendo el mejor detector fuera de dominio con cualquier predictor (AUROC
   en la mezcla 0.79-0.89).

# Piloto v0.10.4 (2): señal "+contexto", incertidumbre inflada por la sorpresa del contexto

Mismo experimento y semillas de piloto (100-102), más dos decisiones: memoria+contexto (varianza predictiva
inflada por max(1, z), con z la sorpresa media de las k mediciones de contexto dejando una fuera: razón de
Birge, sin parámetros) y compuesta+contexto. Nueva métrica: AUROC de la confianza para separar las
predicciones que fallan de las que aciertan, que mide la señal aparte de LTT. Archivos:
`results/compuesta2_*.json`. Medias de 3 semillas.

| Decisión | AUROC Burgers (con. / mezcla) | AUROC adv.-dif. (con. / mezcla) | Sangre: AUROC mezcla | Sangre: cobertura con. | Sangre: mezcla cob. / riesgo |
|---|---|---|---|---|---|
| memoria | 0.74 / 0.63 | 0.73 / 0.72 | 0.55 | 0.99 | 0.99 / 0.07 |
| memoria + desacuerdo | 0.74 / 0.67 | 0.73 / 0.73 | 0.64 | 0.91 | 0.82 / 0.06 |
| **memoria + contexto** | 0.74 / 0.70 | 0.67 / 0.76 | 0.75 | **0.91** | **0.56 / 0.02** |
| compuesta | 0.74 / 0.68 | 0.69 / 0.76 | 0.75 | 0.87 | 0.53 / 0.01 |
| compuesta + contexto | 0.73 / 0.70 | 0.66 / 0.74 | 0.75 | 0.86 | 0.53 / 0.01 |

(En sangre ningún conocido falla, así que su AUROC no existe.) Certificados en Burgers: ninguno; en
advección-difusión: solo una semilla con desacuerdo de agentes, cobertura 0.03.

Qué dice:
1. **La sorpresa del contexto es un buen detector de pacientes fuera de dominio, no de errores dentro.** En
   la mezcla sube el AUROC (sangre 0.55 → 0.75; Burgers 0.63 → 0.70) y, sola y sin compuerta, consigue en
   sangre casi lo mismo que la regla compuesta (riesgo 0.02) con más cobertura de los conocidos (0.91 frente
   a 0.87). En los conocidos no ayuda: Burgers 0.74 → 0.74, advección-difusión 0.73 → 0.67.
2. **Resultado negativo para los dominios de EDP**: ninguna señal pasa de AUROC ≈ 0.75 en lo conocido, y con
   un tercio de fallos eso no basta para certificar riesgo 0.1. Los fallos dentro de dominio vienen del
   error del predictor base en ciertas condiciones, no de que la memoria no entienda al paciente; una señal
   por paciente no los puede ordenar.
3. Consecuencia: en los dominios de EDP la abstención certificable pasa por un predictor base más exacto
   (FNO es muy superior en malla regular; v0.10.2), no por otra señal. La memoria ya se monta sobre FNO (v0.10.3).

# Piloto v0.10.4: regla compuesta y tolerancias propuestas (3 de diciembre de 2026)

`experiments/exp_regla_compuesta.py`, **semillas de piloto 100-102** (no las 0-9 del prerregistro), 10 agentes,
20 épocas, k = 2. Tolerancias propuestas en `configs/preregistro.yaml` (0.25 × DE poblacional, con piso de
medición en sangre), riesgo 0.1, δ = 0.1. Población declarada: 48 conocidos, 16 con cambio visible, 16 con
cambio oculto. Centinela del contexto con α = 0.1 y 300 pacientes propios. Medias de 3 semillas (orientativas).
Archivos: `results/compuesta_*.json`.

**Fallo de la memoria sin abstención según la tolerancia (múltiplo de la DE; conocidos):**

| Dominio | 0.125 DE | 0.25 DE (propuesta) | 0.5 DE |
|---|---|---|---|
| Sangre | 0.02 | 0.00 | 0.00 |
| Burgers | 0.67 | 0.33 | 0.04 |
| Advección-difusión | 0.67 | 0.31 | 0.08 |

**Sangre (las cinco decisiones con certificado; cobertura / riesgo selectivo):**

| Decisión | Certificada | Conocido | Visible | Oculto | Mezcla 60/20/20 | Alarma del centinela (con./vis./ocu.) |
|---|---|---|---|---|---|---|
| memoria | 3/3 | 0.99 / 0.00 | 1.00 / 0.17 | 0.98 / 0.19 | 0.99 / 0.07 | — |
| memoria + desacuerdo | 3/3 | 0.91 / 0.00 | 0.44 / 0.03 | 0.92 / 0.23 | 0.82 / 0.06 | — |
| **compuesta** | 3/3 | 0.87 / 0.00 | 0.00 / — | 0.04 / 0.50 | **0.53 / 0.01** | 0.12 / 1.00 / 0.96 |
| compuesta + desacuerdo | 3/3 | 0.83 / 0.00 | 0.00 / — | 0.04 / 0.50 | 0.51 / 0.01 | 0.12 / 1.00 / 0.96 |
| colmena | 2/3 | 0.22 / 0.07 | 0.00 / — | 0.08 / 0.00 | — | — |

**Burgers y advección-difusión:** con la tolerancia propuesta falla el 31-33 % de lo conocido y **ninguna
decisión se certifica** (una sola semilla de advección-difusión, con cobertura 0.03). El centinela del
contexto alarma en 8-9 % de los conocidos, 38-60 % de los visibles y 58-60 % de los ocultos.

Qué dice el piloto:
1. **La regla compuesta hace lo que se buscaba**: en sangre baja el riesgo de la población mezclada de 0.07
   a 0.01, rechazando al 100 % de los pacientes con cambio visible y al 96 % con cambio oculto, a cambio de
   bajar la cobertura de los conocidos de 0.99 a 0.87. La garantía en lo conocido se mantiene.
2. **En sangre la abstención en lo conocido sigue sin ponerse a prueba**: la memoria no falla ni con 0.125 DE.
   La dificultad de sangre sintética está fuera de dominio, no dentro.
3. **En los dominios de EDP el límite no es la tolerancia sino la señal**: a 0.25 DE falla un tercio de lo
   conocido y la incertidumbre de la posterior no ordena los errores lo bastante bien para certificar un
   riesgo de 0.1 con 400 pacientes; a 0.5 DE casi no hay fallos. Entre los dos no hay una tolerancia que
   haga la prueba a la vez exigente y certificable.

# Resultados v0.10.4: la memoria bayesiana como sistema dentro de Gemelo (3 de diciembre de 2026)

Pregunta: montada dentro de `Gemelo` sobre la colmena del EHO, ¿la memoria bayesiana predice, se abstiene
con garantía y detecta cambios mejor que lo que ya había? `experiments/exp_gemelo_bayes.py`: 10 agentes,
20 épocas, **10 semillas por dominio** (las del prerregistro), CPU, sintético. Poblaciones de
`exp_novedad.py`, 40 pacientes cada una: conocido (regímenes de entrenamiento), cambio visible en las
entradas y cambio oculto (mismas entradas, otra física; en sangre, la ley de Pries). Escalares: error
absoluto medio en la escala de la colmena; campos: RMSE entre la RMS de los campos de la población.
Abstención: certificado LTT con riesgo 0.1, δ = 0.1 repartida entre 3 protocolos (k = 0, 2, 5), tolerancia 1
en la escala de la colmena (la del prerregistro sin confirmar), 400 pacientes de calibración; una consulta
por paciente. La garantía solo vale para "conocido". Centinelas: α = 0.1, 300 pacientes de calibración.
Media ± 1.96 × error estándar entre semillas. Archivos: `results/gemelo_bayes_*.json`.

Una primera campaña (3 semillas) se descartó: calibraba la colmena por cobertura (sin garantía) y la
métrica de campos dividía por la desviación de cada paciente, que puede ser casi cero.

### Burgers (10 semillas)

| escalares, k = 2 | base | colmena | memoria (solo escalares) | memoria (escalares + campos) |
|---|---|---|---|---|
| conocido | 1.83 ± 0.23 | 0.87 ± 0.15 | 0.93 ± 0.11 | 0.67 ± 0.11 |
| visible | 6.15 ± 0.66 | 4.45 ± 0.54 | 2.26 ± 0.37 | 1.83 ± 0.19 |
| oculto | 2.52 ± 0.22 | 0.83 ± 0.07 | 1.23 ± 0.13 | 1.01 ± 0.13 |

| campos, k = 2 | base | colmena | memoria (solo escalares) | memoria (escalares + campos) |
|---|---|---|---|---|
| conocido | 0.45 ± 0.01 | 0.41 ± 0.01 | 1.32 ± 0.12 | 0.37 ± 0.01 |
| visible | 0.71 ± 0.07 | 0.50 ± 0.04 | 5.95 ± 1.29 | 0.67 ± 0.04 |
| oculto | 0.61 ± 0.01 | 0.54 ± 0.01 | 1.60 ± 0.18 | 0.50 ± 0.01 |

| abstención (k = 2) | conocido: cobertura / riesgo | visible: cobertura / riesgo | oculto: cobertura / riesgo |
|---|---|---|---|
| memoria (posterior) | 0.42 ± 0.21 / 0.09 ± 0.05 | 0.28 ± 0.22 / 0.37 ± 0.20 | 0.44 ± 0.22 / 0.28 ± 0.07 |
| memoria + desacuerdo de agentes | 0.35 ± 0.20 / 0.08 ± 0.05 | 0.15 ± 0.10 / 0.28 ± 0.13 | 0.35 ± 0.21 / 0.23 ± 0.11 |
| colmena | 0.05 ± 0.10 / 0.08 | 0.00 ± 0.01 / 0.78 | 0.07 ± 0.14 / 0.13 |
| fallo sin abstención | 0.13 ± 0.03 | 0.59 ± 0.06 | 0.39 ± 0.07 |

Certificados emitidos: memoria 6/10, colmena 1/10

| tasa de alarma (α = 0.1) | conocido | visible | oculto |
|---|---|---|---|
| centinela bayesiano | 0.09 ± 0.04 | 0.80 ± 0.04 | 0.60 ± 0.07 |
| centinela v0.8 | 0.10 ± 0.03 | 0.97 ± 0.03 | 0.50 ± 0.09 |

### Advección-difusión (10 semillas)

| escalares, k = 2 | base | colmena | memoria (solo escalares) | memoria (escalares + campos) |
|---|---|---|---|---|
| conocido | 1.53 ± 0.15 | 0.76 ± 0.10 | 0.96 ± 0.17 | 0.71 ± 0.10 |
| visible | 11.15 ± 1.25 | 10.08 ± 1.15 | 3.06 ± 0.52 | 3.53 ± 0.70 |
| oculto | 4.54 ± 0.50 | 2.90 ± 0.41 | 1.90 ± 0.23 | 1.63 ± 0.23 |

| campos, k = 2 | base | colmena | memoria (solo escalares) | memoria (escalares + campos) |
|---|---|---|---|---|
| conocido | 0.68 ± 0.03 | 0.52 ± 0.02 | 1.91 ± 0.18 | 0.38 ± 0.01 |
| visible | 0.86 ± 0.05 | 0.92 ± 0.03 | 33.81 ± 5.89 | 2.62 ± 0.38 |
| oculto | 1.63 ± 0.09 | 1.78 ± 0.09 | 5.78 ± 0.61 | 1.02 ± 0.11 |

| abstención (k = 2) | conocido: cobertura / riesgo | visible: cobertura / riesgo | oculto: cobertura / riesgo |
|---|---|---|---|
| memoria (posterior) | 0.03 ± 0.06 / 0.00 | 0.00 ± 0.00 / — | 0.03 ± 0.05 / 0.55 |
| memoria + desacuerdo de agentes | 0.06 ± 0.13 / 0.04 | 0.00 ± 0.00 / — | 0.08 ± 0.15 / 0.58 |
| colmena | 0.00 ± 0.00 / — | 0.00 ± 0.00 / — | 0.00 ± 0.00 / — |
| fallo sin abstención | 0.23 ± 0.05 | 0.78 ± 0.05 | 0.64 ± 0.08 |

Certificados emitidos: memoria 1/10, colmena 0/10

| tasa de alarma (α = 0.1) | conocido | visible | oculto |
|---|---|---|---|
| centinela bayesiano | 0.10 ± 0.03 | 0.78 ± 0.04 | 0.81 ± 0.05 |
| centinela v0.8 | 0.11 ± 0.03 | 0.99 ± 0.01 | 1.00 ± 0.00 |

### Sangre (10 semillas)

| escalares, k = 2 | base | colmena | memoria (solo escalares) | memoria (escalares + campos) |
|---|---|---|---|---|
| conocido | 1.00 ± 0.10 | 0.72 ± 0.09 | 0.20 ± 0.03 | 0.15 ± 0.01 |
| visible | 1.95 ± 0.28 | 1.39 ± 0.19 | 0.56 ± 0.08 | 0.63 ± 0.07 |
| oculto | 1.29 ± 0.11 | 1.06 ± 0.11 | 0.78 ± 0.10 | 0.65 ± 0.08 |

| campos, k = 2 | base | colmena | memoria (solo escalares) | memoria (escalares + campos) |
|---|---|---|---|---|
| conocido | 0.07 ± 0.00 | 0.07 ± 0.00 | 0.07 ± 0.01 | 0.04 ± 0.00 |
| visible | 0.15 ± 0.01 | 0.15 ± 0.01 | 0.18 ± 0.02 | 0.10 ± 0.01 |
| oculto | 0.13 ± 0.01 | 0.13 ± 0.01 | 0.22 ± 0.02 | 0.09 ± 0.01 |

| abstención (k = 2) | conocido: cobertura / riesgo | visible: cobertura / riesgo | oculto: cobertura / riesgo |
|---|---|---|---|
| memoria (posterior) | 0.97 ± 0.04 / 0.00 ± 0.00 | 0.99 ± 0.02 / 0.18 ± 0.03 | 0.95 ± 0.05 / 0.18 ± 0.04 |
| memoria + desacuerdo de agentes | 0.92 ± 0.03 / 0.00 ± 0.00 | 0.24 ± 0.10 / 0.07 ± 0.07 | 0.96 ± 0.04 / 0.17 ± 0.04 |
| colmena | 0.12 ± 0.09 / 0.03 ± 0.02 | 0.00 ± 0.00 / 0.00 | 0.06 ± 0.05 / 0.36 ± 0.13 |
| fallo sin abstención | 0.00 ± 0.00 | 0.19 ± 0.03 | 0.18 ± 0.04 |

Certificados emitidos: memoria 10/10, colmena 5/10

| tasa de alarma (α = 0.1) | conocido | visible | oculto |
|---|---|---|---|
| centinela bayesiano | 0.09 ± 0.03 | 0.92 ± 0.05 | 0.98 ± 0.02 |
| centinela v0.8 | 0.13 ± 0.03 | 0.24 ± 0.06 | 0.40 ± 0.12 |

## Qué dicen los datos

1. **Predicción.** Con 2 mediciones, la memoria que observa escalares y campos es la mejor en escalares en
   lo conocido en los tres dominios (sangre 0.15 frente a 0.72 de la colmena; Burgers 0.67 frente a 0.87;
   advección-difusión 0.71 frente a 0.76, dentro del ruido). En campos es la mejor en lo conocido y con
   cambio oculto en los tres dominios. Excepciones: con cambio oculto en Burgers la colmena predice mejor
   los escalares (0.83 frente a 1.01), y con cambio visible en advección-difusión los campos de la memoria
   se degradan (2.62 frente a 0.86 de la base).
2. **Para predecir campos hay que observar campos.** Con solo escalares observados, la memoria predice los
   campos PEOR que la base en todos los dominios (p. ej. 1.91 frente a 0.68 en advección-difusión). La
   memoria de campos es la que debe usarse; es la opción por defecto desde esta versión.
3. **Abstención en lo conocido: el certificado de la memoria es válido y mucho más útil que el de la
   colmena.** Riesgo selectivo ≤ 0.1 en los tres dominios. Cobertura: sangre 0.97 frente a 0.12; Burgers
   0.42 frente a 0.05. La colmena con LTT se certifica en 5 de 10 semillas en sangre, 1 en Burgers y 0
   en advección-difusión.
4. **Pero en sangre la prueba es trivial**: sin abstenerse falla el 0 % de lo conocido. Y en
   advección-difusión falla el 23 %: con riesgo 0.1 nadie se certifica. La tolerancia y el riesgo
   siguen por decidir (`configs/preregistro.yaml`, `por_decidir`); hasta entonces la abstención no se puede
   evaluar con sentido.
5. **Fuera de lo conocido el certificado no protege.** Con cambio oculto la memoria acepta casi todo y falla
   un 17-58 % de lo aceptado. Sumar el desacuerdo entre agentes ayuda solo con cambio visible (sangre:
   cobertura 0.99 → 0.24, riesgo 0.18 → 0.07). La protección fuera de dominio tiene que venir del centinela.
6. **Centinela.** Los dos controlan las falsas alarmas (≈ α). En sangre el bayesiano es muy superior
   (cambio visible 0.92 frente a 0.24; oculto 0.98 frente a 0.40). En los dominios de EDP el de la v0.8
   detecta mejor el cambio visible (0.97-0.99 frente a 0.78-0.80) y, en advección-difusión, el oculto (1.00
   frente a 0.81); en Burgers con cambio oculto, el bayesiano (0.60 frente a 0.50).
7. **Siguiente paso de método:** aceptar una predicción solo si el centinela dice "compatible" y el
   certificado acepta, y calibrar el certificado con esa regla compuesta, para que la garantía siga valiendo.

Coste: unos 17 min por corrida con 4 hilos. En GPU (RTX A4000) la misma corrida es más lenta: modelos y lotes
demasiado pequeños para aprovecharla.

# Resultados v0.10.3: la memoria bayesiana sobre cualquier predictor (2 de diciembre de 2026)

Pregunta: ¿el sistema depende del núcleo del EHO? Sobre cinco predictores base (EHO, EHO sin núcleo, FNO,
Transolver, DeepONet), entrenados como en la v0.10.2, se ajusta la memoria bayesiana de bajo rango,
ahora con los campos como observación y como predicción, sin tocar el predictor. Tres semillas por
dominio; CPU; sintético; 20 pacientes de un régimen no visto. Un solo modelo por base (sin ensamble).
Los errores sin mediciones coinciden con los de la v0.10.2 (mismos modelos). Media [intervalo del 95 %
por remuestreo entre 3 semillas]. Archivos: `results/sistema_*.json`.

### burgers1d (3 semillas)

| Predictor base | Escalares: sin mediciones | propia k=5 | bayesiana k=2 | bayesiana k=5 | Campos: sin mediciones | propia k=5 | bayesiana k=5 | Cobertura 95 % (k=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | 0.308 [0.259, 0.380] | 0.242 [0.188, 0.315] | 0.242 [0.198, 0.304] | 0.207 [0.150, 0.269] | 0.494 [0.454, 0.562] | 0.477 [0.421, 0.569] | 0.445 [0.385, 0.561] | 0.97 |
| EHO, sin núcleo | 0.323 [0.273, 0.374] | 0.278 [0.246, 0.327] | 0.240 [0.227, 0.250] | 0.219 [0.191, 0.261] | 0.526 [0.507, 0.541] | 0.484 [0.464, 0.514] | 0.480 [0.459, 0.496] | 0.98 |
| FNO | 0.267 [0.242, 0.290] | 0.215 [0.192, 0.228] | 0.162 [0.152, 0.173] | 0.148 [0.139, 0.162] | 0.342 [0.292, 0.381] | 0.204 [0.197, 0.212] | 0.164 [0.150, 0.173] | 0.99 |
| Transolver | 0.314 [0.271, 0.387] | 0.285 [0.258, 0.319] | 0.231 [0.165, 0.281] | 0.200 [0.157, 0.244] | 0.565 [0.475, 0.723] | 0.489 [0.448, 0.571] | 0.435 [0.376, 0.531] | 0.97 |
| DeepONet | 0.368 [0.337, 0.396] | 0.318 [0.302, 0.344] | 0.235 [0.203, 0.265] | 0.198 [0.188, 0.206] | 0.460 [0.445, 0.473] | 0.443 [0.428, 0.459] | 0.364 [0.346, 0.385] | 0.95 |

Propia: lectura de memoria en el EHO; ajuste fino afinado en los demás.

| Predictor base | Fallan (k=2) | AUROC de fallo de la desviación | Fallan en la mitad más segura |
| --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | 0.068 | 0.67 [0.58, 0.74] | 0.040 |
| EHO, sin núcleo | 0.085 | 0.76 [0.69, 0.89] | 0.013 |
| FNO | 0.008 | 0.89 [0.69, 1.00] | 0.003 |
| Transolver | 0.070 | 0.70 [0.54, 0.84] | 0.030 |
| DeepONet | 0.070 | 0.78 [0.73, 0.83] | 0.020 |

### edp1d (3 semillas)

| Predictor base | Escalares: sin mediciones | propia k=5 | bayesiana k=2 | bayesiana k=5 | Campos: sin mediciones | propia k=5 | bayesiana k=5 | Cobertura 95 % (k=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | 0.127 [0.112, 0.156] | 0.110 [0.099, 0.117] | 0.106 [0.096, 0.112] | 0.100 [0.093, 0.105] | 0.656 [0.608, 0.682] | 0.647 [0.576, 0.733] | 0.528 [0.517, 0.533] | 0.93 |
| EHO, sin núcleo | 0.119 [0.101, 0.152] | 0.117 [0.100, 0.132] | 0.096 [0.093, 0.100] | 0.093 [0.089, 0.097] | 0.726 [0.686, 0.750] | 0.755 [0.695, 0.807] | 0.540 [0.523, 0.568] | 0.95 |
| FNO | 0.149 [0.121, 0.192] | 0.130 [0.118, 0.144] | 0.100 [0.087, 0.111] | 0.084 [0.076, 0.093] | 0.515 [0.487, 0.529] | 0.339 [0.332, 0.349] | 0.482 [0.437, 0.515] | 0.90 |
| Transolver | 0.124 [0.102, 0.145] | 0.121 [0.110, 0.131] | 0.085 [0.081, 0.086] | 0.078 [0.075, 0.081] | 0.613 [0.581, 0.634] | 0.571 [0.534, 0.608] | 0.522 [0.497, 0.552] | 0.94 |
| DeepONet | 0.139 [0.134, 0.145] | 0.142 [0.129, 0.152] | 0.120 [0.115, 0.129] | 0.111 [0.103, 0.119] | 0.594 [0.583, 0.602] | 0.568 [0.561, 0.576] | 0.542 [0.525, 0.551] | 0.89 |

Propia: lectura de memoria en el EHO; ajuste fino afinado en los demás.

| Predictor base | Fallan (k=2) | AUROC de fallo de la desviación | Fallan en la mitad más segura |
| --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | 0.038 | 0.70 [0.65, 0.75] | 0.020 |
| EHO, sin núcleo | 0.032 | 0.70 [0.47, 0.90] | 0.020 |
| FNO | 0.038 | 0.60 [0.53, 0.69] | 0.023 |
| Transolver | 0.008 | 0.95 [0.92, 1.00] | 0.000 |
| DeepONet | 0.063 | 0.67 [0.58, 0.78] | 0.033 |

### sangre (decaimiento coseno) (3 semillas)

| Predictor base | Escalares: sin mediciones | propia k=5 | bayesiana k=2 | bayesiana k=5 | Campos: sin mediciones | propia k=5 | bayesiana k=5 | Cobertura 95 % (k=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | 0.028 [0.024, 0.032] | 0.014 [0.012, 0.015] | 0.006 [0.005, 0.007] | 0.005 [0.005, 0.006] | 0.052 [0.051, 0.054] | 0.052 [0.051, 0.055] | 0.036 [0.031, 0.042] | 1.00 |
| EHO, sin núcleo | 0.027 [0.025, 0.029] | 0.010 [0.009, 0.011] | 0.007 [0.006, 0.009] | 0.006 [0.005, 0.008] | 0.078 [0.072, 0.088] | 0.078 [0.071, 0.089] | 0.053 [0.049, 0.061] | 0.99 |
| Transolver | 0.028 [0.024, 0.032] | 0.008 [0.008, 0.009] | 0.007 [0.007, 0.007] | 0.005 [0.005, 0.006] | 0.045 [0.043, 0.048] | 0.046 [0.044, 0.050] | 0.025 [0.023, 0.027] | 0.99 |
| DeepONet | 0.028 [0.024, 0.033] | 0.006 [0.006, 0.007] | 0.005 [0.004, 0.006] | 0.005 [0.004, 0.005] | 0.087 [0.085, 0.089] | 0.086 [0.085, 0.087] | 0.021 [0.020, 0.023] | 1.00 |

Propia: lectura de memoria en el EHO; ajuste fino afinado en los demás.

| Predictor base | Fallan (k=2) | AUROC de fallo de la desviación | Fallan en la mitad más segura |
| --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | 0.000 | sin fallos | 0.000 |
| EHO, sin núcleo | 0.000 | sin fallos | 0.000 |
| Transolver | 0.000 | sin fallos | 0.000 |
| DeepONet | 0.000 | sin fallos | 0.000 |

## Lectura (3 semillas: orientativa, no concluyente)

- **Escalares: la memoria bayesiana mejora a la adaptación propia de cada predictor en los 14 pares de
  predictor y dominio, y en las 3 semillas de cada uno (42 de 42).** Con 2 mediciones ya iguala o supera
  a la adaptación propia con 5.
- **Campos: mejora en 13 de los 14 pares.** La excepción es FNO en advección-difusión, donde el ajuste
  fino es claramente mejor (0.34 frente a 0.48, 3 de 3 semillas). En el EHO, cuya memoria no adaptaba los
  campos, ahora sí bajan (advección-difusión: de 0.65 a 0.53; sangre: de 0.052 a 0.036).
- **No depende del núcleo.** Funciona igual sobre el EHO con o sin núcleo de Hopfield, FNO, Transolver y
  DeepONet. El mejor resultado de cada dominio se obtiene sobre el mejor predictor base, que no es el
  EHO: FNO en Burgers (escalares 0.148, campos 0.164), Transolver en escalares de advección-difusión
  (0.078), y DeepONet y Transolver en campos de sangre (0.021 y 0.025).
- **Costo:** 4 a 25 milisegundos por paciente, sin gradiente; el ajuste fino tarda 40 a 340.
- **Cobertura del intervalo del 95 %:** entre 0.89 y 1.00. Algo amplia en sangre y algo corta en
  advección-difusión sobre FNO y DeepONet.
- **Abstención: evidencia débil.** Con las tolerancias propuestas en el prerregistro fallan entre el 0 %
  y el 8 % de las predicciones (en sangre, ninguna), así que el AUROC se calcula con muy pocos fallos. La
  desviación predictiva ordena los fallos mejor que el azar en todos los casos medibles (0.60 a 0.95) y la
  mitad más segura falla menos que el conjunto. No se calculó el certificado.
- La prueba de no inferioridad prerregistrada no es evaluable con 3 semillas.

## Advertencias

- La memoria se ajusta con los residuos del conjunto de entrenamiento del propio predictor.
- El ajuste fino usa una rejilla pequeña (10 o 30 pasos; tasa 0.001 o 0.003); con más pasos podría mejorar.
- Las líneas base son implementaciones compactas propias. Un modelo por base: falta con ensamble.
- τ, que atempera la verosimilitud de los campos, queda entre 0.08 y 0.18: los puntos de un campo aportan
  mucha menos información que si fueran independientes.

---

# Resultados v0.10.2: líneas base de operador y ablación del núcleo (2 de diciembre de 2026)

Tres semillas por dominio; CPU; datos sintéticos; 25 épocas; 80 pacientes de entrenamiento de dos
regímenes; prueba en 20 pacientes de un régimen intermedio no visto. Mismos datos, optimizador y pérdida
para todos. Las líneas base son implementaciones compactas propias (`eho/operadores.py`), no los códigos
oficiales. Con k mediciones, los modelos con memoria leen el contexto sin gradiente; los demás se ajustan
por paciente (pasos y tasa elegidos en validación). Media [intervalo del 95 % por remuestreo
entre 3 semillas, que con tan pocas es casi el mínimo y el máximo]. Archivos: `results/lineas_base_*.json`. Parámetros del EHO: tras compactar expertos.

### burgers1d (3 semillas)

| Modelo | Adaptación | Parámetros | Escalares k=0 | k=2 | k=5 | Campos k=0 | k=5 | Entrenar (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | memoria | 54,405 | 0.308 [0.259, 0.380] | 0.285 [0.252, 0.341] | 0.242 [0.188, 0.315] | 0.494 [0.454, 0.562] | 0.477 [0.421, 0.569] | 44 |
| EHO, núcleo de atención | memoria | 105,188 | 0.326 [0.226, 0.386] | 0.270 [0.257, 0.286] | 0.237 [0.214, 0.262] | 0.548 [0.533, 0.573] | 0.518 [0.487, 0.548] | 42 |
| EHO, atención compartida | memoria | 67,268 | 0.304 [0.291, 0.317] | 0.267 [0.230, 0.297] | 0.242 [0.210, 0.276] | 0.514 [0.480, 0.531] | 0.515 [0.505, 0.534] | 44 |
| EHO, sin núcleo | memoria | 48,308 | 0.323 [0.273, 0.374] | 0.291 [0.273, 0.319] | 0.278 [0.246, 0.327] | 0.526 [0.507, 0.541] | 0.484 [0.464, 0.514] | 42 |
| EHO, sin memoria | ajuste fino | 180,626 | 0.298 [0.276, 0.330] | 0.318 [0.311, 0.328] | 0.281 [0.257, 0.297] | 0.507 [0.497, 0.527] | 0.465 [0.454, 0.476] | 22 |
| MLP por punto | ajuste fino | 116,611 | 0.343 [0.329, 0.358] | 0.412 [0.380, 0.435] | 0.363 [0.338, 0.401] | 0.637 [0.619, 0.650] | 0.658 [0.637, 0.696] | 12 |
| FNO | ajuste fino | 62,179 | 0.267 [0.242, 0.290] | 0.239 [0.233, 0.246] | 0.215 [0.192, 0.228] | 0.342 [0.292, 0.381] | 0.204 [0.197, 0.212] | 10 |
| DeepONet | ajuste fino | 61,251 | 0.368 [0.337, 0.396] | 0.344 [0.290, 0.403] | 0.318 [0.302, 0.344] | 0.460 [0.445, 0.473] | 0.443 [0.428, 0.459] | 4 |
| Transolver | ajuste fino | 80,442 | 0.314 [0.271, 0.387] | 0.327 [0.293, 0.361] | 0.285 [0.258, 0.319] | 0.565 [0.475, 0.723] | 0.489 [0.448, 0.571] | 20 |

### edp1d (3 semillas)

| Modelo | Adaptación | Parámetros | Escalares k=0 | k=2 | k=5 | Campos k=0 | k=5 | Entrenar (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | memoria | 54,725 | 0.127 [0.112, 0.156] | 0.113 [0.100, 0.124] | 0.110 [0.099, 0.117] | 0.656 [0.608, 0.682] | 0.647 [0.576, 0.733] | 31 |
| EHO, núcleo de atención | memoria | 105,508 | 0.111 [0.098, 0.119] | 0.110 [0.101, 0.123] | 0.109 [0.097, 0.122] | 0.755 [0.752, 0.760] | 0.760 [0.749, 0.781] | 28 |
| EHO, atención compartida | memoria | 67,588 | 0.111 [0.092, 0.137] | 0.111 [0.089, 0.125] | 0.110 [0.091, 0.131] | 0.667 [0.623, 0.724] | 0.681 [0.653, 0.726] | 30 |
| EHO, sin núcleo | memoria | 48,628 | 0.119 [0.101, 0.152] | 0.121 [0.101, 0.134] | 0.117 [0.100, 0.132] | 0.726 [0.686, 0.750] | 0.755 [0.695, 0.807] | 25 |
| EHO, sin memoria | ajuste fino | 180,626 | 0.123 [0.116, 0.132] | 0.159 [0.153, 0.162] | 0.139 [0.123, 0.148] | 0.618 [0.605, 0.634] | 0.607 [0.586, 0.629] | 14 |
| MLP por punto | ajuste fino | 116,611 | 0.135 [0.130, 0.142] | 0.150 [0.139, 0.158] | 0.144 [0.141, 0.146] | 0.769 [0.745, 0.788] | 0.767 [0.763, 0.774] | 8 |
| FNO | ajuste fino | 62,179 | 0.149 [0.121, 0.192] | 0.149 [0.122, 0.197] | 0.130 [0.118, 0.144] | 0.515 [0.487, 0.529] | 0.339 [0.332, 0.349] | 7 |
| DeepONet | ajuste fino | 61,251 | 0.139 [0.134, 0.145] | 0.147 [0.145, 0.151] | 0.142 [0.129, 0.152] | 0.594 [0.583, 0.602] | 0.568 [0.561, 0.576] | 3 |
| Transolver | ajuste fino | 80,442 | 0.124 [0.102, 0.145] | 0.144 [0.137, 0.148] | 0.121 [0.110, 0.131] | 0.613 [0.581, 0.634] | 0.571 [0.534, 0.608] | 14 |

### sangre (decaimiento coseno) (3 semillas)

| Modelo | Adaptación | Parámetros | Escalares k=0 | k=2 | k=5 | Campos k=0 | k=5 | Entrenar (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EHO (núcleo de Hopfield) | memoria | 56,297 | 0.028 [0.024, 0.032] | 0.016 [0.013, 0.017] | 0.014 [0.012, 0.015] | 0.052 [0.051, 0.054] | 0.052 [0.051, 0.055] | 40 |
| EHO, núcleo de atención | memoria | 107,080 | 0.032 [0.025, 0.045] | 0.022 [0.010, 0.034] | 0.020 [0.010, 0.032] | 0.058 [0.053, 0.066] | 0.058 [0.053, 0.067] | 37 |
| EHO, atención compartida | memoria | 69,160 | 0.029 [0.025, 0.031] | 0.015 [0.013, 0.017] | 0.014 [0.013, 0.015] | 0.059 [0.052, 0.065] | 0.058 [0.052, 0.067] | 37 |
| EHO, sin núcleo | memoria | 50,200 | 0.027 [0.025, 0.029] | 0.010 [0.010, 0.011] | 0.010 [0.009, 0.011] | 0.078 [0.072, 0.088] | 0.078 [0.071, 0.089] | 41 |
| EHO, sin memoria | ajuste fino | 191,978 | 0.030 [0.025, 0.034] | 0.019 [0.017, 0.020] | 0.014 [0.013, 0.014] | 0.049 [0.045, 0.052] | 0.043 [0.038, 0.048] | 29 |
| MLP por punto | ajuste fino | 117,252 | 0.087 [0.024, 0.209] | 0.075 [0.012, 0.201] | 0.073 [0.006, 0.204] | 0.052 [0.051, 0.054] | 0.055 [0.053, 0.057] | 17 |
| FNO | no aplica (sin malla regular) | | | | | | | |
| DeepONet | ajuste fino | 57,124 | 0.028 [0.024, 0.033] | 0.012 [0.010, 0.013] | 0.006 [0.006, 0.007] | 0.087 [0.085, 0.089] | 0.086 [0.085, 0.087] | 6 |
| Transolver | ajuste fino | 80,827 | 0.028 [0.024, 0.032] | 0.016 [0.014, 0.018] | 0.008 [0.008, 0.009] | 0.045 [0.043, 0.048] | 0.046 [0.044, 0.050] | 25 |

## Lectura (3 semillas: orientativa, no concluyente)

- **Campos: FNO gana con mucha diferencia donde hay malla.** Error relativo con k = 5: 0.20 frente a 0.48
  del EHO en Burgers y 0.34 frente a 0.65 en advección-difusión, en las 3 semillas de cada dominio. El
  EHO no es competitivo en la predicción de campos sobre malla regular.
- **La memoria del EHO no adapta los campos.** Su error de campos es igual con k = 0 que con k = 5 en los
  tres dominios: la memoria guarda y corrige escalares. El ajuste fino sí usa los campos medidos del
  paciente (FNO pasa de 0.34 a 0.20 en Burgers).
- **Escalares, sangre: el ajuste fino de DeepONet y de Transolver gana con k = 5** (0.006 y 0.008 frente
  a 0.014 del EHO, 3 de 3 semillas). Con k = 2 están empatados (0.012 a 0.016).
- **Escalares, advección-difusión: el EHO gana a todas las líneas base ajustadas** (0.110 frente a 0.121
  a 0.144; 3 de 3 semillas frente a FNO, DeepONet y MLP). En Burgers, EHO y FNO empatan.
- **Ablación del núcleo de Hopfield: no hay evidencia de que aporte exactitud.** En escalares, Hopfield,
  atención convencional, atención compartida y sin núcleo quedan dentro del ruido entre semillas; en
  sangre, el modelo SIN núcleo es mejor en las 3 semillas (0.010 frente a 0.014). En campos, el núcleo de
  Hopfield es mejor que no tener núcleo en sangre y en advección-difusión (3 de 3) y que la atención
  convencional en advección-difusión (3 de 3), pero no en Burgers. Cuesta lo mismo entrenarlo.
- **Lo que sí distingue al EHO** es adaptarse sin gradiente (una lectura de memoria, sin copia del modelo
  ni optimizador por paciente) y con menos parámetros tras compactar. La exactitud no lo distingue.
- La prueba de no inferioridad prerregistrada no es evaluable con 3 semillas (mínimo 5).

## Advertencias

- Líneas base de tamaño reducido y sin búsqueda de hiperparámetros de arquitectura; el EHO tampoco la tuvo.
- La rejilla del ajuste fino es pequeña (10 o 30 pasos; tasa 0.001 o 0.003; todos los pesos).
- MLP por punto en sangre tiene una semilla que no converge (0.209); su media no es representativa.
- FNO no aplica a sangre (nube de puntos sin malla). No se probaron MAML ni MC dropout.

---

# Resultados v0.10.1: auditoría de la v0.10.0 (2 de diciembre de 2026)

Detalle en `docs/AUDITORIA_v0.10.md`. Una semilla; CPU; datos sintéticos.

**Se retira un resultado de la v0.10.0.** "La regla de parada con ganancia medida se detiene a las 12
simulaciones" (sección C de la v0.10, más abajo) lo producían dos defectos de la referencia (apartaba
siempre los casos nuevos y no los contaba en la primera ronda). Corregidos, la regla no se detuvo: usó
las 24 simulaciones (error del ensamble en lo nuevo 0.621; codicioso 0.644). El riesgo tras cada
reajuste oscila más (0.47 a 0.64) que la ganancia que se quiere medir.

**Tolerancias prerregistradas (propuestas, sin confirmar).** Sangre: falla el 0.8 % de las predicciones
y el certificado se obtiene aceptando todo. Burgers: falla el 10.3 % y con 90 pacientes de calibración no
se certifica nada, ni con riesgo 0.2. Advección-difusión: sin medir.

**Este archivo estuvo truncado de la v0.9.5 a la v0.10.0** (cada versión solo traía su propia sección).
Se reconstruyó a partir de los zips entregados; no se perdió nada.

Los resultados A y B de la v0.10 (memoria bayesiana y qué medir) no dependen de los defectos corregidos.

---

# Resultados v0.10: memoria bayesiana, diseño de mediciones y ganancia medida (27 de noviembre de 2026)

Detalle en `docs/v0.10_MEMORIA_BAYESIANA_Y_PRERREGISTRO.md`. **Una semilla por dominio, en CPU y con
datos sintéticos: indicativo.** 30 pacientes (mitad de un régimen intermedio no visto); de cada uno, 4
condiciones objetivo y 8 candidatas a medirse. Error absoluto medio en el objetivo.

## A. Adaptación con pocas mediciones (elegidas al azar)

| Dominio | Método | k = 0 | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|---|
| burgers1d | Sin mediciones (base) | 0.5099 | 0.5099 | 0.5099 | 0.5099 |
| burgers1d | Memoria del EHO | 0.5099 | 0.3220 | 0.3020 | 0.2775 |
| burgers1d | Memoria bayesiana | 0.5099 | 0.2434 | 0.2373 | 0.1914 |
| burgers1d | Cobertura del intervalo del 95 % (bayesiana) | 1.00 | 0.99 | 0.97 | 0.98 |
| sangre | Sin mediciones (base) | 0.0419 | 0.0419 | 0.0419 | 0.0419 |
| sangre | Memoria del EHO | 0.0419 | 0.0283 | 0.0255 | 0.0252 |
| sangre | Memoria bayesiana | 0.0419 | 0.0144 | 0.0105 | 0.0073 |
| sangre | Cobertura del intervalo del 95 % (bayesiana) | 1.00 | 0.98 | 0.98 | 0.99 |

- La memoria bayesiana reduce el error frente a la memoria del EHO en los dos dominios y en todos los k.
- Su intervalo del 95 % cubre entre el 97 % y el 99 %: la incertidumbre está bien calibrada, algo conservadora.
- No hay ningún paso de gradiente al adaptar: es álgebra lineal de r x r por paciente.

## B. Qué medirle a un paciente (predicción con la memoria bayesiana)

| Dominio | Criterio para elegir | 1 medición | 2 mediciones | 3 mediciones |
|---|---|---|---|---|
| burgers1d | Al azar | 0.2625 | 0.2326 | 0.2078 |
| burgers1d | Desacuerdo entre agentes | 0.2720 | 0.2107 | 0.2079 |
| burgers1d | D-óptimo | 0.2014 | 0.1968 | 0.1966 |
| burgers1d | Orientado al objetivo | 0.1996 | 0.1959 | 0.1932 |
| sangre | Al azar | 0.0142 | 0.0093 | 0.0094 |
| sangre | Desacuerdo entre agentes | 0.0121 | 0.0099 | 0.0088 |
| sangre | D-óptimo | 0.0122 | 0.0092 | 0.0080 |
| sangre | Orientado al objetivo | 0.0113 | 0.0084 | 0.0077 |

- Elegir por información (D-óptimo u orientado al objetivo) supera al azar y al desacuerdo entre agentes.
  En Burgers, UNA medición bien elegida da el error de TRES al azar.
- El desacuerdo entre agentes (el sondeo de v0.8) no es consistentemente mejor que el azar: gana en unos
  casos y pierde en otros, como ya se vio en v0.9.1.
- La diferencia entre D-óptimo y orientado al objetivo es pequeña aquí, porque el objetivo son otras
  condiciones del mismo paciente; debería crecer cuando el objetivo sea una cantidad derivada (perfusión).

## C. Regla de parada con ganancia medida (Burgers, reserva que se agota en la ronda 2)

| Regla de parada | Simulaciones usadas | Error en lo nuevo (agentes) | Error en lo nuevo (ensamble) |
|---|---|---|---|
| Sorpresa (v0.9) | 16 de 24 | 0.678 | 0.654 |
| Ganancia medida (v0.10) | 12 de 24 | 0.577 | 0.537 |

- Con ganancia medida la campaña se detiene a las 12 simulaciones, justo cuando la reserva deja de traer
  casos nuevos; con la sorpresa seguía hasta 16. Es un ahorro del 50 % frente al presupuesto de 24.
- El error final no es peor (0.577 frente a 0.678), aunque de esas 12 simulaciones 3 se apartaron como
  referencia y no se usaron para aprender. Que sea MENOR es probablemente ruido de una semilla.
- "Agentes" es el promedio de los errores individuales; "ensamble", el error de la media de predicciones.
- Una semilla y un dominio: hay que repetirlo antes de afirmarlo, y con la prueba de no inferioridad
  prerregistrada frente al codicioso con presupuesto completo (que aquí no se corrió).

## Advertencias

- La comparación A no incluye el ajuste fino afinado ni el árbitro en este mismo protocolo: hay que
  añadirlos antes de afirmar que la memoria bayesiana es la mejor opción.
- La memoria bayesiana no participa todavía en la abstención certificada ni en el centinela.
- Advección-difusión no se corrió en esta ronda.

---

# Resultados v0.9.7: cuarta auditoría externa (27 de noviembre de 2026)

Detalle en `docs/AUDITORIA_EXTERNA_v0.9.6.md`. Esta versión corrige errores de método y de código; no
trae resultados nuevos salvo dos comprobaciones.

## Señal de abstención elegida solo con la referencia (sangre, semilla 1)

La señal se elige con el conjunto de referencia y se congela antes de mirar calibración y prueba:
**clasificador** (AUROC 0.94 en la referencia). El certificado es por observación
(una consulta al azar por paciente); las otras dos columnas son lecturas clínicas NO certificadas.

| Riesgo pedido | Cobertura certificada | Riesgo por observación | Riesgo medio por paciente | Pacientes con algún fallo |
|---|---|---|---|---|
| 0.1 | nada | — | — | — |
| 0.2 | 54% | 0.11 | 0.12 | 24% |
| 0.3 | 97% | 0.26 | 0.26 | 60% |

Lectura: que el riesgo por observación esté acotado no significa que un paciente no tenga ningún fallo.
Para afirmar algo por paciente hay que certificar con esa unidad. Una semilla: orientativo.

## Energía del núcleo de Hopfield: descenso garantizado

Con el paso por defecto (α = 0.1), 0 % de pasos con energía creciente (como en v0.9.6). Con pasos
grandes (α = 2 y α = 20) el paso fijo viola en ~25 % de los pasos; el modo `armijo` da 0 % en todos los
casos, por construcción. Con α = 0.1 ambos modos dan exactamente la misma energía final.

## Sin cambios en los resultados anteriores

La inspección unificada no cambia los números con 2 mediciones de contexto (la corrida de comprobación
reproduce los de la v0.9.6); sí cambia el comportamiento con 5. Los resultados previos a la v0.9.4 siguen
pendientes de regenerar.

---

# Resultados v0.9.6: corrección de los errores que persistían (27 de noviembre de 2026)

Detalle en `docs/PENDIENTES_v0.9.6.md`.

## Señales de abstención (2 semillas por dominio): AUROC para detectar predicciones fallidas

| Señal de confianza | burgers1d | edp1d | sangre |
|---|---|---|---|
| desviacion | 0.70 | 0.49 | 0.69 |
| mad | 0.61 | 0.48 | 0.58 |
| distancia | 0.70 | 0.49 | 0.69 |
| inspeccion | 0.53 | 0.46 | 0.73 |
| confianza | 0.53 | 0.46 | 0.73 |
| colmena | 0.63 | 0.46 | 0.66 |
| clasificador | 0.69 | 0.56 | 0.76 |

Lectura: **el apoyo de la colmena no es la mejor señal en ningún dominio.** La desviación entre agentes
la supera en Burgers y en sangre, y un clasificador ligero (desviación, MAD e inspección) es la mejor o
empata en los tres. En advección-difusión ninguna señal separa bien (≈ 0.5). La colmena cuesta unos
38 ms por predicción; las demás, casi nada.

## Cobertura certificable con la rejilla LTT corregida

**burgers1d, semilla 1** (27% de fallos en la prueba). Cobertura certificada (riesgo real):

| Señal | riesgo 0.1 | riesgo 0.2 | riesgo 0.3 |
|---|---|---|---|
| desviacion | nada | nada | 83% (0.20) |
| mad | nada | nada | nada |
| distancia | nada | nada | 84% (0.21) |
| inspeccion | nada | nada | nada |
| confianza | nada | nada | nada |
| colmena | nada | nada | nada |
| clasificador | nada | nada | 79% (0.19) |

**sangre, semilla 1** (27% de fallos en la prueba). Cobertura certificada (riesgo real):

| Señal | riesgo 0.1 | riesgo 0.2 | riesgo 0.3 |
|---|---|---|---|
| desviacion | nada | 65% (0.14) | 100% (0.27) |
| mad | nada | nada | 99% (0.27) |
| distancia | nada | 69% (0.15) | 99% (0.27) |
| inspeccion | nada | 48% (0.14) | 78% (0.21) |
| confianza | nada | 68% (0.18) | 68% (0.18) |
| colmena | nada | nada | 91% (0.25) |
| clasificador | nada | 54% (0.11) | 97% (0.26) |

Lectura:
- Hasta v0.9.5 no se certificaba nada con ningún riesgo: la secuencia de umbrales empezaba con muy pocos
  casos y un solo fallo la detenía. Con la rejilla informada por los datos de referencia sí se certifica,
  y **el riesgo real queda por debajo del riesgo pedido en todos los casos certificados**.
- Con riesgo 0.1 sigue sin certificarse nada cuando el 27 % de las predicciones falla: es un límite de
  los datos y de la tolerancia elegida (2 veces el error mediano), no del procedimiento.
- La colmena certifica menos cobertura que la desviación entre agentes o el clasificador con el mismo riesgo.
- Una semilla por dominio en esta tabla: orientativo.

## Energía del núcleo de Hopfield con pasos discretos

`EHOCentral.energy_trace()`: 480 muestras por dominio (Burgers, sangre, advección-difusión), 3 pasos, con
el modelo sin entrenar y entrenado: **0 % de pasos con energía creciente**. Evidencia empírica; no es
una cota.

## Formato de despliegue seguro

El archivo de despliegue se lee sin ejecutar código y da predicciones idénticas al modelo original
(diferencia 0.0 en escalares, campos, apoyo y aceptación), también después de compactar.

---

# Resultados v0.9.5: tercera auditoría externa y auditoría propia (27 de noviembre de 2026)

Detalle en `docs/AUDITORIA_EXTERNA_v0.9.4.md`: 14 hallazgos del evaluador confirmados (11 corregidos,
3 parciales) y 4 errores propios encontrados y corregidos.

## ¿Hace falta la dinámica de abejas para abstenerse?

`experiments/exp_abstencion.py`: mismos agentes, misma predicción (la media) y la misma certificación
Learn-then-Test (riesgo 0.1, δ = 0.1, 90 pacientes de calibración) para siete puntuaciones de confianza.
Prueba: 60 pacientes de regímenes conocidos y de uno intermedio. **Una semilla por dominio** (la segunda
se cortó por tiempo). AUROC: detectar fallos (mayor es mejor). AURC: área bajo la curva riesgo-cobertura
(menor es mejor).

| Puntuación de confianza | burgers1d: AUROC / AURC | edp1d: AUROC / AURC | sangre: AUROC / AURC |
|---|---|---|---|
| desviacion | 0.67 / 0.759 | 0.57 / 0.700 | 0.60 / 0.612 |
| mad | 0.56 / 0.984 | 0.52 / 0.795 | 0.54 / 0.645 |
| distancia | 0.66 / 0.763 | 0.56 / 0.704 | 0.61 / 0.612 |
| inspeccion | 0.48 / 1.025 | 0.47 / 0.772 | 0.77 / 0.510 |
| confianza | 0.48 / 1.027 | 0.46 / 0.787 | 0.77 / 0.509 |
| colmena | 0.58 / 0.853 | 0.52 / 0.718 | 0.67 / 0.543 |
| clasificador | 0.66 / 0.739 | 0.54 / 0.706 | 0.73 / 0.542 |

Certificación con el mismo procedimiento:

| Puntuación | burgers1d: cobertura certificada / riesgo real | edp1d: cobertura certificada / riesgo real | sangre: cobertura certificada / riesgo real |
|---|---|---|---|
| desviacion | sin certificar | sin certificar | sin certificar |
| mad | sin certificar | sin certificar | sin certificar |
| distancia | sin certificar | sin certificar | sin certificar |
| inspeccion | sin certificar | sin certificar | sin certificar |
| confianza | sin certificar | sin certificar | sin certificar |
| colmena | sin certificar | sin certificar | sin certificar |
| clasificador | sin certificar | sin certificar | sin certificar |

(burgers1d: 34% de fallos, colmena 37.6 ms por predicción; edp1d: 25% de fallos, colmena 37.6 ms por predicción; sangre: 20% de fallos, colmena 38.5 ms por predicción.)

Las conclusiones de esta tabla están en `docs/AUDITORIA_EXTERNA_v0.9.4.md` y deben repetirse con más
semillas antes de cambiar valores por defecto.

## Aclaración sobre la comparación de la v0.9.4

Los tres mecanismos de agregación se calibraron para una cobertura objetivo del 80 % en validación: no
comparten umbral numérico ni cobertura exacta en la prueba, y no se usó LTT. Esa tabla compara el error
de la agregación, no la abstención certificada.

---

# Resultados v0.9.4: segunda auditoría externa (27 de noviembre de 2026)

97 pruebas pasan (2 solo con GPU). Detalle punto por punto en `docs/AUDITORIA_EXTERNA_v0.9.3.md`.
Los 21 hallazgos de código se confirmaron; 18 corregidos y 3 con arreglo parcial.

## El hallazgo principal: la colmena calibrada era un promedio

Hasta v0.9.3 el predictor calibrado devolvía siempre la media aritmética de los agentes: el ganador de
la dinámica de abejas nunca cambiaba el valor predicho. Corregido, se compararon las tres opciones con
los mismos agentes y el mismo umbral (`experiments/exp_prediccion_colectiva.py`; error escalar MAE,
2 semillas por dominio; sangre con decaimiento coseno):

| Dominio (semillas) | Conjunto | Promedio de errores de agentes | Media | Ponderada | Ganador |
|---|---|---|---|---|---|
| burgers1d (2) | conocido | 0.3315 | 0.2974 | 0.2971 | 0.3112 |
| burgers1d (2) | intermedio | 0.2864 | 0.2451 | 0.2457 | 0.2606 |
| edp1d (2) | conocido | 0.1359 | 0.1067 | 0.1080 | 0.1199 |
| edp1d (2) | intermedio | 0.1365 | 0.1105 | 0.1120 | 0.1241 |
| sangre (2) | conocido | 0.0350 | 0.0298 | 0.0285 | 0.0290 |
| sangre (2) | intermedio | 0.0295 | 0.0235 | 0.0233 | 0.0232 |

- **El centro ganador de la colmena es peor que la media**: +5.2 % de error en promedio (peor en Burgers
  y en advección-difusión; igual en sangre).
- **La media ponderada por confianza no se distingue de la media simple** (-0.5 %).
- **Promediar sí ayuda**: la media de las predicciones tiene 10-22 % menos error que el promedio de los
  errores individuales de los agentes.
- Por eso `colmena.prediccion` queda en `media` por defecto; `ganador` y `ponderada` son opciones.

**Consecuencia para el artículo:** la dinámica de abejas no mejora la predicción. Lo que aporta la
colmena es el apoyo con el que se decide abstenerse (y, en el aprendizaje activo, la regla de parada).
Debe describirse como "ensamble con abstención colectiva calibrada", no como "decisión colectiva de la
predicción".

## Resultados anteriores que quedan invalidados hasta regenerarlos

- Los errores de los experimentos de presupuesto y parada (v0.7-v0.9.3) son el promedio de los errores de
  los agentes, no el error del predictor conjunto. `exp_presupuesto.py` ahora reporta ambos.
- Con semilla 0, la reserva de candidatos compartía semillas con el entrenamiento. Las semillas están
  ahora en rangos separados y el experimento comprueba por huellas que no haya episodios repetidos.
- Las alarmas por paciente (v0.9.2) estimaban s0 con los mismos pacientes de calibración, y el sondeo
  activo no usaba el mismo protocolo al calibrar. Corregido; falta repetir las cifras.
- Sigue pendiente de la v0.9.3: repetir todo con el conjunto de evolución separado.

Nada de esto se ha vuelto a correr todavía, salvo la comparación de arriba.

---

# Resultados v0.9.3: correcciones de la auditoría externa (27 de noviembre de 2026)

83 pruebas pasan (2 solo con GPU). Detalle punto por punto en `docs/AUDITORIA_EXTERNA_v0.9.2.md`.

Los 13 hallazgos de código de la auditoría se confirmaron. 11 están corregidos; 2 tienen arreglo parcial
(formato de archivo seguro; consistencia integral entre campos y escalares).

**Afirmaciones que se retiran o se acotan:**
- La martingala del centinela NO garantiza falsas alarmas "en cualquier momento". La única garantía es
  la alarma por paciente (marginal, bajo intercambiabilidad de pacientes).
- La garantía Learn-then-Test solo vale con calibración independiente (ahora obligatoria) y con la
  rejilla de umbrales fijada con otros datos.
- La función de Lyapunov de la ecología vale con parámetros congelados; no demuestra estabilidad del
  sistema que aprende. La energía de Hopfield decrece en tiempo continuo; el paso discreto no tiene cota.
- La regla de forrajeo no es óptima en sentido de aprendizaje activo: usa el error antes de aprender.

**Hallazgo propio al corregir la red microvascular:** con la tolerancia fija de 1e-10, el acoplamiento
hematocrito-flujo del árbol de 4 niveles nunca convergía (se estanca en ~1e-7) y el resultado se
devolvía sin aviso. Ahora hay tolerancia de 1e-6, 100 iteraciones e indicador `convergio`.

**Comprobación de que la regla de parada corregida sigue funcionando** (reserva agotada en la ronda 2,
semilla 0): para a las 16 simulaciones en los dos dominios, como antes. Error en lo nuevo: sangre 0.064
(antes 0.060), Burgers 0.594 (antes 0.581). Una semilla; las diferencias están dentro del ruido visto.
Estas corridas ya incluyen la recalibración tras cada incorporación.

Los resultados de versiones anteriores NO se han repetido con el conjunto de evolución separado ni con
la rejilla LTT nueva: hay que regenerarlos en el clúster antes de citarlos.

---

# Resultados v0.9.2: alarma por paciente y regla de parada en sangre (26 de noviembre de 2026)

71 pruebas pasan (2 solo con GPU). Sangre con decaimiento coseno. 3 semillas en la alarma, 2 en la parada.

## 1. Alarma calibrada por paciente

La martingala por muestra daba 0-12.5 % de falsas alarmas en sangre porque las muestras de un paciente
no son independientes. Ahora (`Centinela.patient_alarms`) el estadístico es la sorpresa media del
paciente y su p-valor conformal se calcula frente a 60 pacientes de calibración: los pacientes sí son
intercambiables, así que P(alarma | paciente conocido) ≤ α.

| Semilla | Falsas alarmas en 64 conocidos nuevos | Alarma en cambio visible | Alarma en cambio oculto | AUROC oculto |
|---|---|---|---|---|
| 0 | 3.1 % | 25 % | 25 % | 0.66 |
| 1 | 7.8 % | 19 % | 19 % | 0.84 |
| 2 | 1.6 % | 25 % | 25 % | 0.90 |
| Media | **4.2 % (8 de 192)**, α = 5 % | 23 % | 23 % | 0.80 |

- **La cota se cumple**: 4.2 % en promedio con α = 5 %. La garantía es marginal (en promedio sobre
  conjuntos de calibración), por eso una semilla puede quedar en 7.8 %.
- **La potencia es baja en sangre**: con α = 5 % solo se alarma el 19-25 % de los pacientes con cambio,
  aunque la AUROC sea 0.80. Separa en promedio, pero pocos pacientes superan el umbral estricto. Con 8
  muestras por paciente y la discrepancia pequeña de la ley de Pries, no da para más: es un límite real.
- En Burgers (semilla 0, tasa constante) la potencia es alta: falsas alarmas 4.7 % en 64 conocidos;
  alarma en el 94 % de los pacientes con cambio visible y en el 75 % con cambio oculto (AUROC 0.98 y 0.91).

## 2. Regla de parada en sangre (reserva que se agota en la ronda 2; verdad = ley de Pries)

Error escalar en lo nuevo (policitemia). Inicial: 0.092 (semilla 0).

| Semilla | Colmena: simulaciones / error | Codicioso con 16 | Codicioso con 20 | Codicioso con 24 |
|---|---|---|---|---|
| 0 | 16 / 0.060 | 0.060 | 0.048 | 0.072 |
| 1 | 16 / 0.063 | 0.063 | 0.072 | 0.052 |

- **La regla para a las 16 simulaciones en las dos semillas: 33 % de ahorro.** Tras agotarse los casos
  nuevos gasta dos rondas más (el tiempo de rendición) y se detiene.
- **Sin pérdida medible**: 0.060 y 0.063 frente a 0.072 y 0.052 del codicioso con 24 (media 0.062 en
  ambos). Seguir simulando casos conocidos no mejora: el error del codicioso sube y baja entre 0.048 y
  0.072, que es ruido de reentrenamiento.
- Hasta la simulación 16 la colmena y el codicioso eligen exactamente lo mismo en sangre: la colmena
  aporta la decisión de parar, no una mejor elección.
- Junto con Burgers (v0.9: 16 simulaciones en las dos semillas, pérdidas de 0.01 y 0.10), la afirmación
  defendible es: "la regla de parada ahorra un tercio de las simulaciones cuando la reserva deja de
  traer casos nuevos, sin pérdida en sangre y con una pérdida pequeña en Burgers". 2 semillas por dominio.

---

# Resultados v0.9.1: sangre repetida con decaimiento coseno (26 de noviembre de 2026)

Un núcleo de CPU. Novedad: 3 semillas con cada tasa. Pocos ejemplos y curvas: 2 semillas. IC del 95 %
por bootstrap entre semillas (con 2-3 semillas son orientativos). `EHO_TASA=coseno` en los experimentos;
`entrenamiento.tasa: coseno` en la configuración (ya activado en `configs/sangre.yaml`).

## 1. Pocos ejemplos en sangre (error escalar)

| Variante | Tasa constante: k = 1 / 2 / 5 | Decaimiento coseno: k = 1 / 2 / 5 |
|---|---|---|
| Sin memoria | 0.046 / 0.046 / 0.047 | 0.033 / 0.033 / 0.034 |
| Memoria completa | 0.038 / 0.036 / 0.036 | 0.024 / **0.019** / 0.017 |
| Ajuste fino afinado | 0.025 / 0.018 / 0.013 | 0.025 / 0.022 / 0.020 |
| Árbitro rápido-lento | 0.020 / 0.016 / 0.012 | 0.018 / **0.015** / **0.012** |
| Árbitro triple | (no corrido) | **0.018** / 0.016 / 0.013 |

- **Con decaimiento coseno, la memoria vuelve a competir en sangre**: iguala o supera al ajuste fino en
  k = 2 (0.019 frente a 0.022) y k = 5 (0.017 frente a 0.020). Los intervalos se solapan (2 semillas):
  es "empata o gana", no "gana".
- Con tasa constante, el ajuste fino ganaba claramente (0.013 frente a 0.036 en k = 5).
- **El árbitro es lo más sólido**: el mejor o empatado con el mejor en las dos condiciones y en todos
  los k, con los intervalos más estrechos (k = 5: [0.0117, 0.0118] con coseno).

## 2. Cambios en sangre (3 semillas, AUROC media [IC 95 %])

| Detector | Visible, constante | Visible, coseno | Oculto, constante | Oculto, coseno |
|---|---|---|---|---|
| Mahalanobis en entradas crudas | 1.00 | 1.00 | 0.44 | 0.44 |
| Plasmodial coseno | 0.82 [0.71, 0.89] | 0.95 [0.92, 0.99] | 0.49 | 0.45 |
| Varianza del ensamble | 0.74 [0.59, 0.85] | 0.96 [0.90, 1.00] | 0.48 | 0.46 |
| Inspección del sitio | 0.75 | 0.79 | 0.68 [0.63, 0.72] | 0.68 [0.59, 0.78] |
| **Centinela** | 0.75 [0.48, 0.95] | 0.71 [0.65, 0.77] | **0.83 [0.67, 0.97]** | **0.80 [0.66, 0.90]** |
| Centinela, 3 muestras al azar | 0.71 | 0.64 | 0.76 | 0.72 |
| Centinela, 3 muestras por sondeo | 0.66 | 0.56 | 0.73 | 0.64 |

- **El cambio oculto en sangre (la ley de Pries como verdad) sí se detecta**: centinela 0.80-0.83 frente
  a 0.68 de la inspección y ~0.45 de todo detector sin etiquetas. En v0.7-v0.8 parecía indetectable; lo
  que cambió es usar todo el contexto del paciente (v0.9). El intervalo es ancho.
- En el cambio visible (policitemia) el centinela no es la herramienta: basta Mahalanobis sobre las
  entradas (1.00). El decaimiento coseno sí mejora mucho los detectores basados en el modelo
  (plasmodial 0.82 → 0.95; ensamble 0.74 → 0.96) y estrecha los intervalos.
- **El sondeo activo empeora en sangre** (oculto 0.64-0.73 frente a 0.72-0.76 al azar). Ayuda en
  Burgers y perjudica en sangre: no es general y no debe afirmarse como mecanismo.
- Falsas alarmas de la martingala en pacientes conocidos: 0-12.5 % por corrida (0, 1 o 2 pacientes de
  16), media 5 %. Con α = 0.05 está en el límite: las muestras de un mismo paciente no son
  independientes y la garantía es por secuencia intercambiable. Hay que calibrar por paciente
  (una e-valor por paciente) antes de afirmar la cota en sangre.

## 3. Curvas de aprendizaje en sangre con coseno (k = 2, 2 semillas)

| Episodios por régimen | Sin memoria | Memoria completa |
|---|---|---|
| 5 | 0.098 | 0.115 |
| 10 | 0.041 | 0.051 |
| 20 | 0.055 | 0.036 |
| 40 | 0.033 | **0.019** |

Misma conclusión que con tasa constante: la memoria ayuda a partir de unos 20 episodios por régimen y
estorba con 5-10. La curva sin memoria sigue sin ser monótona (0.041 con 10, 0.055 con 20): con 2
semillas no se distingue de ruido.

## Qué queda de las afirmaciones del artículo, en sangre

1. Pocos ejemplos: defendible como "la memoria iguala al ajuste fino sin pasos de gradiente, y el
   árbitro supera a ambos", con decaimiento coseno. No como "la memoria gana".
2. Novedad: el cambio oculto se detecta con el centinela (0.80-0.83); el visible, con las entradas.
3. Menos simulaciones: no demostrado en sangre (la regla de parada solo se probó en Burgers).
4. Abstención: la cota de falsas alarmas está en el límite en sangre; falta la calibración por paciente.

---

# Resultados v0.9: auditoría de eficiencia y reformulaciones (26 de noviembre de 2026)

70 pruebas pasan (2 solo con GPU). Todo en UN núcleo de CPU. Semillas: 3 en novedad (Burgers y
advección-difusión) y estabilidad; 2 en curvas de aprendizaje y parada; 1 en sangre y en el árbitro triple.

## 1. Dónde se iba el costo

| Hallazgo | Cambio | Efecto medido |
|---|---|---|
| El 92 % de los parámetros estaba en 12 expertos; la ecología deja vivos 2 | `EHOCentral.compact()` | 193 mil → 54 mil parámetros (−72 %); predicciones idénticas |
| El centinela hacía un paso por muestra y por agente | LOO enmascarado en un paso por agente (`k=None`) | A pasos en vez de A·B; además detecta mejor (tabla 2) |
| `consolidate` recalculaba el estado del lote | reutiliza el del paso hacia adelante | un paso menos por el núcleo de Hopfield por lote (no medido aparte) |
| La colmena integraba 1,500 pasos por cada muestra en abstención | corte cuando el apoyo deja de cambiar y la suma de apoyos no alcanza el quórum | los empates entre opciones buenas no se cortan (prueba) |

Costo actual: 20 épocas con 80 episodios tardan 9-18 s; la inferencia, 0.16-0.24 ms por muestra.

## 2. Centinela con todo el contexto del paciente (3 semillas, AUROC media [IC 95 %])

| Detector | Burgers visible | Burgers oculto | Adv.-dif. visible | Adv.-dif. oculto |
|---|---|---|---|---|
| Inspección del sitio (v0.7) | 0.88 [0.87, 0.90] | 0.74 [0.68, 0.85] | 0.91 | 0.89 [0.86, 0.94] |
| Centinela v0.8 (contexto de 2) | 0.99 | 0.77 [0.72, 0.84] | 0.96 | 1.00 |
| **Centinela v0.9 (contexto completo)** | 0.96 [0.92, 0.99] | **0.93 [0.91, 0.96]** | 0.97 | **1.00** |
| 3 muestras al azar | 0.83 [0.66, 0.93] | 0.75 [0.70, 0.80] | 0.95 | 0.96 |
| **3 muestras por sondeo activo** | **0.93 [0.90, 0.96]** | **0.82 [0.79, 0.85]** | 0.97 | 0.98 |

- El cambio oculto en Burgers pasa de 0.77 a 0.93 al usar las 7 muestras restantes como contexto.
- **El sondeo activo ahora sí se sostiene con 3 semillas** en Burgers (oculto 0.82 frente a 0.75;
  visible 0.93 frente a 0.83, con intervalos que apenas se tocan). En v0.8.1, con contexto de 2, no.
- Martingala (α = 0.05): 0 falsas alarmas en conocidos en las 6 corridas. Alarma en el cambio oculto:
  75-100 % en advección-difusión, 0-31 % en Burgers (8 muestras por paciente dan poca evidencia).
- **Sangre (1 semilla) sigue siendo el punto débil**: centinela 0.48 visible y 0.67 oculto; inspección
  0.78 y 0.63. Los resultados de sangre cambian mucho de una corrida a otra (ver punto 5).

## 3. Regla de parada reformulada (Burgers, reserva que se agota en la ronda 2)

Antes, la ganancia de una simulación era max(s − 1, 0): la mitad de los casos conocidos contaban como
aprendizaje. Ahora es max(s / s_ref − 1, 0), con s_ref = percentil 90 del error en lo conocido.

| Semilla | Colmena v0.9: simulaciones / error | Codicioso con 16 | Codicioso con 24 |
|---|---|---|---|
| 0 | 16 / 0.581 | 0.564 | 0.571 |
| 1 | 16 / 0.657 | 0.611 | 0.561 |

Para a las 16 en las dos semillas (ahorro del 33 %; en v0.8 paraba en una de dos). Pierde 0.01 y 0.10
frente al codicioso con 24. Nota: estas corridas usaron `umbral_util = 0`; el valor por defecto quedó
en 0.1 para que la regla también pare cuando la referencia no está calibrada.

## 4. Árbitro entre tres predictores (memoria episódica, completa y ajuste fino; 1 semilla)

| Dominio | Variante | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|
| Adv.-dif. | Mejor predictor solo (memoria episódica) | 0.113 | 0.107 | 0.101 |
| | Árbitro rápido-lento (v0.8) | 0.115 | 0.112 | 0.109 |
| | **Árbitro triple** | **0.102** | **0.100** | **0.098** |
| Burgers | Árbitro rápido-lento / triple, k = 5 | | | 0.249 / 0.248 |

## 5. Estabilidad del entrenamiento (sin memoria, 3 semillas, error escalar)

| Dominio | Ecología | Tasa constante (por semilla) | Decaimiento coseno (por semilla) |
|---|---|---|---|
| Sangre | sí | 0.056, 0.036, 0.102 | **0.035, 0.030, 0.034** |
| Sangre | no | 0.059, 0.045, 0.049 | 0.039, 0.030, 0.034 |
| Burgers | sí | 0.335, 0.359, 0.349 | 0.349, 0.301, 0.319 |
| Burgers | no | 0.353, 0.337, 0.329 | 0.353, 0.319, 0.340 |

En sangre el decaimiento coseno baja el error a la mitad y casi elimina la variación entre semillas.
En Burgers los escalares cambian poco y los campos empeoran (0.50 → 0.55 con ecología). Queda como
opción (`fit_central(schedule="coseno")`), no por defecto. `experiments/exp_estabilidad.py`.

## 6. Curvas de aprendizaje: ¿la memoria ahorra simulaciones? (k = 2, 2 semillas)

| Episodios por régimen | Sangre: sin / con memoria | Burgers: sin / con memoria |
|---|---|---|
| 5 | 0.093 / 0.066 | 0.349 / 0.387 |
| 10 | 0.050 / 0.053 | 0.388 / 0.370 |
| 20 | 0.036 / 0.032 | 0.334 / 0.329 |
| 40 | 0.046 / 0.020 | 0.349 / 0.267 |

**La memoria no reduce las simulaciones necesarias cuando hay muy pocas.** Su ventaja crece con los
datos: necesita 20-40 episodios por régimen para aprender a leer. Lo que los datos respaldan es que
aprovecha mejor las simulaciones, no que hagan falta menos. La curva sin memoria en sangre no es
monótona (0.036 con 20, 0.046 con 40) por la inestabilidad del punto 5.

## 7. Descartado

- Reconstruir la memoria plasmodial al final NO causaba la regresión que se sospechaba: con y sin
  reconstrucción, 0.0201 / 0.0202 en sangre, 0.267 / 0.261 en Burgers, 0.129 / 0.123 en adv.-dif. (k = 2).

## Pendiente

- Repetir sangre con decaimiento coseno en todos los experimentos (novedad, pocos ejemplos, curvas).
- Árbitro triple y curvas de aprendizaje con más semillas; regla de parada con `umbral_util = 0.1`.
- 10 semillas en el clúster. No implementados: agentes no informados, gating por contexto, MC dropout, MAML.

---

# Resultados v0.8.1: lo que se pudo resolver sin el clúster (25 de noviembre de 2026)

Todo en CPU. **Tres semillas donde se indica, una en el resto.** IC del 95 % por bootstrap entre semillas
(con 3 semillas son anchos y orientativos). Las tablas se regeneran con `python3 analisis/estadistica.py`.

## 1. Cambio oculto y visible: centinela (3 semillas en Burgers y advección-difusión)

| Detector | Burgers visible | Burgers oculto | Adv.-dif. visible | Adv.-dif. oculto |
|---|---|---|---|---|
| Mahalanobis en la clave (mejor sin etiquetas) | 0.81 [0.77, 0.87] | 0.47 | 0.99 | 0.51 |
| Plasmodial resistencia | 0.78 [0.66, 0.89] | 0.46 | 0.99 | 0.50 |
| Varianza del ensamble | 0.79 [0.76, 0.82] | 0.51 | 0.48 | 0.51 |
| Inspección del sitio (v0.7) | 0.89 [0.89, 0.90] | 0.69 [0.58, 0.81] | 0.91 | 0.92 [0.89, 0.94] |
| **Centinela: sorpresa normalizada** | **0.99 [0.98, 1.00]** | **0.77 [0.72, 0.84]** | 0.96 [0.91, 0.99] | **1.00** |
| Centinela: martingala | 0.99 | 0.77 [0.73, 0.82] | 0.96 | 1.00 |
| Centinela, 3 muestras al azar | 0.92 | 0.61 [0.56, 0.66] | 0.93 | 0.98 |
| Centinela, 3 muestras por sondeo activo | 0.92 | 0.63 [0.57, 0.72] | 0.95 | 0.99 |

- **El centinela se sostiene con 3 semillas**: supera a la inspección en el cambio oculto (0.77 frente a 0.69
  en Burgers; 1.00 frente a 0.92 en advección-difusión) y en el visible de Burgers (0.99 frente a 0.89).
- **El sondeo activo no se sostiene**: la ventaja de la semilla 0 (0.72 frente a 0.60) era ruido; con 3
  semillas queda en 0.63 frente a 0.61. No debe afirmarse en el artículo tal como está.
- Con 3 semillas, los detectores sin etiquetas son más débiles en Burgers de lo que parecía con una
  (kNN en la clave 0.68 [0.51, 0.86]); ninguno pasa de 0.5 en el cambio oculto, como predice la teoría.
- Detector tipo CA1 (energía de Hopfield sobre los nodos): visible 0.66-0.68 en Burgers, 0.99 en
  advección-difusión, 0.75 en sangre. No mejora a los demás: se deja como opción (`novedad: energia`).
- Martingala (α = 0.05, 8 muestras por paciente): falsas alarmas en conocidos 0 %, 0 %, 0 %, 0 %, 6 %
  y 6 % (una de 16) en las seis corridas; cambio oculto 94-100 % en advección-difusión y 0 % en Burgers
  (8 muestras no acumulan evidencia suficiente aunque la AUROC sea 0.77).
- **Sangre (1 semilla): el centinela ayuda poco** (visible 0.80, oculto 0.60; la inspección daba 0.57 y
  0.52). En el cambio visible gana Mahalanobis sobre las entradas (0.99). La ley de Pries como cambio
  oculto sigue casi indetectable: la colmena la predice casi igual de bien que lo conocido.

## 2. Pocos ejemplos: árbitro rápido-lento (error escalar MAE)

| Dominio | Variante | k = 1 | k = 2 | k = 5 |
|---|---|---|---|---|
| Burgers (3 semillas) | Memoria completa | 0.296 | **0.254** | 0.237 |
| | Ajuste fino afinado | 0.375 | 0.361 | 0.298 |
| | Árbitro | **0.284** | 0.263 | **0.225** |
| Adv.-dif. (1 semilla) | Memoria episódica | **0.113** | **0.107** | **0.101** |
| | Memoria completa | 0.172 | 0.181 | 0.184 |
| | Ajuste fino afinado | 0.175 | 0.150 | 0.134 |
| | Árbitro (completa + ajuste) | 0.132 | 0.128 | 0.118 |
| Sangre (1 semilla) | Memoria completa | 0.058 | 0.056 | 0.055 |
| | Ajuste fino afinado | **0.024** | **0.018** | **0.011** |
| | Árbitro | 0.024 | 0.018 | 0.011 |

- El árbitro nunca queda lejos del mejor de sus dos componentes y a veces los supera (Burgers k = 1 y 5).
  Cumple su papel: no hay que elegir a mano entre memoria y ajuste fino.
- **En sangre, con esta configuración (40 episodios por régimen, 20 épocas), la memoria no adapta nada**
  (0.058 → 0.055) y el ajuste fino afinado gana por mucho. Con la configuración original (60 episodios,
  30 épocas, `exp_central_fewshot.py`) la memoria sí adapta: 0.057 sin contexto → 0.0149 con k = 2 →
  0.0145 con k = 5, frente a 0.0151 y ~0.010 del ajuste fino. Es decir, en sangre la memoria empata con
  el ajuste fino en k = 2 y pierde en k = 5, y su ventaja depende de cuánto se entrenó.
  **La afirmación 1 no se sostiene en sangre tal como está escrita.**
- Aviso: en esa corrida, la memoria completa sin contexto empeoró frente a v0.6 (0.026 → 0.057) y con
  contexto quedó algo peor (0.0115 → 0.0149). Puede ser efecto de reconstruir la memoria plasmodial al
  final del entrenamiento (v0.7) o ruido de una semilla; hay que medirlo con `rebuild=False`.
- En advección-difusión, la memoria episódica sola es la mejor y la completa la empeora: el árbitro
  debería arbitrar también entre memorias.

## 3. Regla de parada con reserva que se agota (Burgers; casos nuevos solo en las rondas 0 y 1)

| Semilla | Codicioso: simulaciones / error | Colmena v0.8: simulaciones / error | Ahorro | Pérdida |
|---|---|---|---|---|
| 0 | 24 / 0.571 | 16 / 0.619 | 33 % | +0.047 |
| 1 | 24 / 0.561 | 24 / 0.606 | 0 % | +0.046 |

La regla paró en una semilla de dos. En la otra siguió gastando aunque ya no había casos nuevos: los
conocidos todavía dejaban ganancia por encima del umbral. El ahorro existe pero no es fiable todavía;
hay que afinar `umbral_util` y `rendicion` con más semillas. La colmena queda ~0.05 por encima del
codicioso en error en ambas.

## 4. Ecología en aprendizaje continuo (sangre: sano → prediabetes → DT2; 3 semillas)

| Variante | Error final medio | Olvido en sano | Especies |
|---|---|---|---|
| Sin ecología | 0.177 [0.111, 0.306] | -0.122 | 4 |
| Ecología (Lotka-Volterra) | **0.119 [0.114, 0.123]** | -0.312 | 2 |
| Ecología con sucesión | 0.118 [0.115, 0.122] | -0.300 | 2 |

- **La ecología sí ayuda en aprendizaje continuo**: menor error y, sobre todo, mucha menos variación
  entre semillas (sin ecología una semilla se fue a 0.306). Confirma lo que predice la teoría: sirve
  cuando el entorno cambia, no en tareas estáticas.
- **La sucesión no cambia nada** aquí (0.118 frente a 0.119).
- **Diagnóstico de Chesson: 0 de 1 pares cumple la desigualdad de coexistencia** en todas las etapas y
  semillas; quedan 2 especies con solapamiento de nicho alto (0.62-0.99). Las dos especies que
  sobreviven no coexisten de forma estable según el criterio: se mantienen por el piso de abundancia,
  no por reparto de nichos. El beneficio viene de la selección (extinguir expertos malos), no de la
  diversidad. Así debe describirse.

## 5. Errores corregidos

- `load_state_dict` fallaba en el ajuste fino con memorias de tamaño variable (`exp_central_fewshot.py`
  estaba roto desde v0.4): ahora `train_central.load_flexible`.

## Pendiente

- 10 semillas en el clúster; sangre con más de una semilla en todo.
- Medir el efecto de reconstruir la memoria (`rebuild`) sobre la lectura en sangre.
- No implementados: agentes no informados (Couzin 2011), gating por contexto (Masse 2018), MC dropout, MAML.

---

# Resultados v0.8: mecanismos biológicos con modelo matemático (26 de noviembre de 2026)

66 pruebas pasan (2 solo con GPU). **Una semilla, en CPU: indicativo.** Las cifras del artículo salen
de `experiments/rejilla.py` con 10 semillas.

## Qué se implementó

| Mecanismo | Organismo y referencia | Archivo | Propiedad que se prueba |
|---|---|---|---|
| Parar por valor marginal + tiempo de rendición | Forrajeo; Charnov 1976, McNamara 1982 | `forrajeo.py`, `gemelo.proponer` | Maximiza ganancia por simulación; nunca para en frío |
| Separar compromiso (quórum) de parada | *Temnothorax*; Pratt y Sumpter 2006 | `gemelo.proponer` (`activo.parada: mvt`, por defecto) | Si la colmena se traba, se compromete con el de mayor valor |
| Inhibición cruzada creciente σ(t) y descubrimiento mínimo γ_min | Abejas; Seeley et al. 2012, Pais et al. 2013 | `colony.py` (`urgency_sigma`, `gamma_min`) | Sin congelamiento ni abstención perpetua |
| Sorpresa normalizada ACh/NE | Yu y Dayan 2005 | `centinela.py` | Error relativo a la incertidumbre esperada |
| Martingala de prueba conformal | Vovk et al. 2003, 2021 | `centinela.py` | Falsa alarma ≤ α en cualquier momento (Ville) |
| Adaptación por retroalimentación integral | Quimiotaxis de *E. coli* | `Centinela.adaptativo` | Responde a cambios, no al nivel basal |
| Sondeo activo | Peces eléctricos, murciélagos | `centinela.elegir_sondeo` | Qué k muestras medir, sin etiquetas |
| Árbitro rápido-lento por precisión inversa | Sistemas complementarios; Daw et al. 2005 | `mezcla.py` | Varianza mínima: envolvente inferior de memoria y ajuste fino |
| Sucesión (épocas pioneras sin Lotka-Volterra) | Sucesión ecológica | `train_central.py` (`modelo.sucesion`) | Sin selección mientras las aptitudes son ruido |
| Diagnóstico de coexistencia de Chesson | Chesson 2000 | `ecology.chesson_diagnostic` | ρ < κ_i/κ_j < 1/ρ: explica cuándo la ecología puede ayudar |

Error corregido: el ajuste fino de `baselines.py` (v0.7) cargaba el estado en un modelo nuevo y fallaba
con las memorias de tamaño variable; ahora se copia el modelo entero.

## Parada (Burgers, presupuesto de 4 por ronda, 4 rondas)

| Estrategia | Simulaciones | Error escalar en lo nuevo | Campos en lo nuevo |
|---|---|---|---|
| Inicial | 0 | 1.436 | 6.09 |
| Valor codicioso | 16 | **0.546** | 2.47 |
| Colmena v0.7 (quórum decide parar) | 4 | 0.972 | 3.37 |
| Colmena v0.8 (forrajeo + urgencia) | 16 | 0.647 (0.565 con 12) | **2.29** |

La v0.8 ya no se detiene antes de tiempo: elige 4 de 4 casos nuevos en cada ronda y baja de 0.972 a
0.647. Aquí la regla no paró, y era lo correcto: cada ronda traía 6 candidatos nuevos que seguían
enseñando (ganancia marginal por encima de la tasa media). Queda 0.10 por encima del codicioso al
final, aunque en la ronda 3 estuvo por debajo (0.565 contra 0.589): con una semilla es ruido. Falta un
escenario donde parar sea lo correcto (reserva que se agota de casos nuevos) para medir el ahorro.

## Cambio oculto y visible (AUROC, semilla 0)

| Detector | Burgers visible | Burgers oculto | Adv.-dif. visible | Adv.-dif. oculto |
|---|---|---|---|---|
| Mejor sin etiquetas (v0.7) | 0.89 | 0.49 | 1.00 | 0.54 |
| Inspección del sitio (v0.7) | 0.89 | 0.68 | 0.92 | 0.89 |
| **Centinela: sorpresa normalizada** | **0.98** | **0.76** | 0.98 | **1.00** |
| Centinela: martingala conformal | 0.98 | 0.73 | 0.98 | 1.00 |
| Centinela con 3 muestras al azar | 0.96 | 0.60 | 0.97 | 0.99 |
| Centinela con 3 muestras por sondeo activo | 0.93 | **0.72** | 0.92 | 1.00 |

Tasa de alarma de la martingala (α = 0.05; 8 muestras por paciente): conocidos 0 % en ambos dominios
(control de falsas alarmas); oculto 100 % en advección-difusión y 0 % en Burgers (la evidencia de 8
muestras no basta para cruzar 1/α = 20); visible 56-75 %.

**Lectura.** Normalizar el error por la incertidumbre esperada es lo que más ayuda: sube el cambio
oculto de 0.68 a 0.76 en Burgers y de 0.89 a 1.00 en advección-difusión. Con solo 3 muestras por
paciente, elegirlas por desacuerdo entre agentes sube el cambio oculto de 0.60 a 0.72 en Burgers; para
el cambio visible el sondeo no ayuda (0.93 frente a 0.96).

## Pocos ejemplos (Burgers, régimen intermedio, error escalar MAE / campos L2 relativo)

| Variante | k = 1 | k = 2 | k = 5 |
|---|---|---|---|
| Sin memoria | 0.334 / 0.50 | 0.334 / 0.49 | 0.344 / 0.49 |
| Memoria completa | 0.335 / 0.59 | 0.290 / 0.60 | 0.268 / 0.60 |
| Ajuste fino afinado | 0.365 / 0.59 | 0.317 / 0.56 | 0.287 / 0.49 |
| **Árbitro rápido-lento** | **0.326 / 0.48** | **0.274 / 0.47** | **0.249 / 0.46** |

El árbitro queda por debajo de ambas curvas en todos los k, en escalares y en campos (la propiedad de
varianza mínima). En Burgers la memoria completa ya le gana al ajuste fino también con k = 5 (0.268
frente a 0.287), pero empeora los campos; el árbitro conserva lo mejor de cada uno. El ajuste fino
cuesta 0.06-0.07 s por paciente y la memoria 0.006 s.

## Pendiente

- 10 semillas (`experiments/rejilla.py`) y el escenario de reserva que se agota para la regla de parada.
- Medir el diagnóstico de Chesson y la sucesión en aprendizaje continuo (sano → prediabetes → DT2).
- Discrepancia CA1 (energía de Hopfield) como detector, agentes no informados (Couzin 2011) y gating por
  contexto (Masse 2018): recomendados en la revisión, no implementados.

---

# Resultados v0.7: auditoría para Nature Computational Science (26 de noviembre de 2026)

60 pruebas pasan (2 solo corren con GPU). **Una sola semilla por experimento, en CPU: son
indicativos.** Las cifras para el artículo salen de `experiments/rejilla.py` con 10 semillas.

## Cambios

1. **Memoria plasmodial: dos errores corregidos.** (a) Los nodos se guardaban con la clave del episodio y
   la novedad de un candidato se preguntaba sin contexto: dos espacios distintos. Ahora cada nodo guarda
   también su posición sin contexto. (b) Los nodos escritos durante el entrenamiento quedaban en el espacio
   de codificadores viejos. Ahora la red se reconstruye con el codificador final (`rebuild_memory`).
2. **Novedad por resistencia efectiva de Kirchhoff** (`modelo.novedad: resistencia`). Un primer intento con
   conductancia a tierra baja (0.1) no separaba lo lejano de lo cercano: la resistencia a tierra tapaba la
   distancia. Con 10 sí separa, y un nodo usado de forma sostenida tiene menos resistencia que uno poco usado.
   La fórmula cerrada coincide con la solución directa del laplaciano aumentado (prueba).
3. **Abstención con garantía Learn-then-Test** (`colmena.calibracion: ltt`), una consulta por paciente.
   La secuencia de umbrales empieza en el mínimo número de casos que puede dar significancia
   (22 con riesgo 0.1 y δ = 0.1); si empezara en 1 se detendría siempre en el primer paso.
4. Líneas base, Burgers con resolvedor real, ley de Pries como verdad oculta, PDEBench, dominio desde
   archivo, The Well, rejilla y estadística: ver README.

## Novedad: AUROC frente a casos conocidos (`exp_novedad.py`, semilla 0)

Cambio visible: alta frecuencia (advección-difusión, Burgers) o policitemia (sangre).
Cambio oculto: régimen extremo de parámetros ocultos; en sangre, la ley de Pries como verdad.

| Detector | Adv.-dif. visible | Adv.-dif. oculto | Burgers visible | Burgers oculto | Sangre visible | Sangre oculto |
|---|---|---|---|---|---|---|
| Mahalanobis, entradas crudas | 0.94 | 0.47 | 0.52 | 0.47 | **0.99** | 0.52 |
| kNN coseno, clave de memoria | **1.00** | 0.54 | 0.86 | 0.44 | 0.98 | 0.46 |
| Mahalanobis, estado global | 0.98 | 0.48 | **0.89** | 0.47 | 0.96 | 0.51 |
| Plasmodial coseno (v0.6 → v0.7) | 0.98 → 0.95 | 0.47 | 0.42 → 0.82 | 0.47 | 0.64 → 0.86 | 0.49 |
| Plasmodial resistencia | 0.98 | 0.48 | **0.89** | 0.43 | 0.81 | 0.46 |
| Varianza del ensamble | 0.43 | 0.49 | 0.82 | 0.52 | 0.62 | 0.48 |
| Inspección del sitio (usa etiquetas) | 0.92 | **0.89** | **0.89** | **0.68** | 0.57 | 0.52 |

**Lectura.**
- Las correcciones de la memoria plasmodial importan: en Burgers pasa de 0.42 a 0.82 (coseno) y 0.89
  (resistencia); en sangre de 0.64 a 0.86.
- **Pero la memoria plasmodial no supera a un detector simple en el mismo espacio.** Con un cambio visible,
  kNN o Mahalanobis sobre representaciones del modelo llegan igual o más alto. En sangre y en
  advección-difusión basta con las entradas crudas: esas pruebas son fáciles. Burgers es el único dominio
  donde hacen falta rasgos aprendidos, por eso debe ser el dominio principal de la figura 3.
- La resistencia supera al coseno en Burgers (0.89 frente a 0.82) y en advección-difusión (0.98 frente a
  0.95), y queda por debajo en sangre (0.81 frente a 0.86). Con una semilla no se puede decidir; el valor por
  defecto sigue siendo `coseno`.
- **Con un cambio oculto, ningún detector sin etiquetas funciona** (AUROC ≈ 0.5). Solo la inspección del
  sitio lo detecta (0.89 y 0.68). Esto es lo que el artículo puede afirmar con fuerza.
- En sangre, la ley de Pries no se detecta ni por inspección (0.52): la colmena extrapola bien a ese tercer
  modelo y la discrepancia es pequeña frente al error típico.

## Qué simular a presupuesto igual (`exp_presupuesto.py`, Burgers, semilla 0)

4 rondas; reserva por ronda de 24 episodios conocidos y 6 nuevos (alta frecuencia); 4 simulaciones por
ronda para las líneas base. Error escalar (MAE) y de campos (L2 relativo) en lo nuevo.

| Estrategia | Simulaciones | Escalares, nuevo | Campos, nuevo | Escalares, conocido |
|---|---|---|---|---|
| Inicial | 0 | 1.436 | 6.09 | 0.307 |
| Aleatoria | 16 | 0.840 | 4.89 | 0.250 |
| Novedad codiciosa | 16 | 0.688 | **2.09** | 0.251 |
| Valor codicioso (la señal de la colmena, sin abejas) | 16 | **0.599** | 2.44 | **0.244** |
| Varianza del ensamble | 16 | 0.605 | 2.17 | 0.290 |
| Core-set | 16 | 0.724 | 2.58 | 0.273 |
| Colmena | **3** | 0.997 | 6.58 | 0.257 |

**Lectura.**
- Cualquier estrategia informada le gana al azar con el mismo presupuesto (0.60-0.72 frente a 0.84).
  Valor codicioso y varianza del ensamble quedan empatados.
- **La colmena para demasiado pronto en Burgers.** Por simulación elige bien: con 3 simulaciones su error
  (0.997) es menor que el de la curva codiciosa interpolada en 3 (1.18). Pero se detiene tras 3 y termina
  en 0.997 frente a 0.599 del codicioso con 16. Sus campos empeoran en la última ronda (4.88 → 6.58).
- Consecuencia para el artículo: la afirmación 3 no se sostiene hoy en Burgers. Antes de 10 semillas hay
  que revisar el umbral de paro (por ejemplo, exigir que la inspección haya visto la región nueva antes de
  parar, o calibrar `valor_minimo`), y reportar ahorro y pérdida juntos.

## Pendiente

- 10 semillas en el clúster (`experiments/rejilla.py`), incluidos `exp_pocos_ejemplos.py` (no se corrió aquí).
- Probar el lector de PDEBench y el conversor de The Well con archivos reales.
- MC dropout y MAML como líneas base (no implementados).

---

# Resultados v0.6: fábrica de modelos y regla de paro de la colmena (25 de noviembre de 2026)

48 pruebas pasan. Datos sintéticos, 2 semillas, 4 rondas con hasta 4 simulaciones por ronda.
Script: `experiments/exp_activo_v06.py`, escrito con la API del Gemelo (la misma que se usará con datos reales).

## Cambios

1. **Fábrica de modelos.** Configuración en YAML (`configs/`), registro de dominios, clase `Gemelo`
   (entrenar, calibrar, predecir, proponer, incorporar, guardar, cargar), línea de comandos
   (`python -m eho ...`) y plantilla de dominio nuevo. Un modelo para otra enfermedad o campo se genera
   sin tocar el código del EHO. El archivo `.eho` no guarda los datos de entrenamiento.
2. **Valor por inspección.** Cada caso simulado se compara con lo que la colmena predecía ANTES de
   aprenderlo, y ese error se guarda junto al caso. Un candidato vale la pena si es nuevo **o** si los casos
   simulados cerca de él salieron mal: v = 1 − (1 − v_novedad)(1 − v_error).
3. **Exploradoras.** Si la colmena se abstiene, se simula un candidato cuya vecindad aún no se ha
   inspeccionado. Así la colmena deja de simular cuando ya comprobó que predice bien, no cuando
   simplemente no sabe.

## Error final en casos nuevos (escalares MAE; campos L2 relativo) y simulaciones usadas

| Corrida | Inicial | Al azar | Colmena v0.5 (novedad) | v0.6 sin exploradoras | v0.6 con exploradoras |
|---|---|---|---|---|---|
| Adv.-dif. s0, campos | 5.08 | 2.57 (16 sim.) | 1.73 (10) | **1.38** (12) | 2.37 (7) |
| Adv.-dif. s1, campos | 4.77 | 2.82 (16) | 1.59 (8) | **1.50** (7) | **1.50** (9) |
| Sangre s0, escalares | 0.081 | **0.036** (16) | 0.054 (1) | 0.054 (1) | 0.039 (4) |
| Sangre s1, escalares | 0.093 | 0.036 (16) | 0.056 (6) | **0.035** (9) | 0.040 (8) |

Error en casos conocidos: sin cambios relevantes entre estrategias (advección-difusión 0.46–0.49 en
campos, desde 0.54–0.57 al inicio; sangre 0.020–0.038 en escalares, desde 0.029–0.039).

## Lectura

- **El valor por inspección corrige el paro prematuro.** En 3 de 4 corridas, v0.6 sin exploradoras
  termina con menos error en lo nuevo que v0.5 (en la cuarta empata). En sangre s1 iguala al azar con
  9 simulaciones en vez de 16. En advección-difusión s0 sigue simulando en la última ronda, cuando
  v0.5 ya se había detenido.
- **Arranque en frío.** En sangre s0 la novedad nunca se dispara con la policitemia. Como nada se
  simula, tampoco hay error que medir, y la colmena se queda quieta (v0.5 y v0.6 sin exploradoras:
  1 simulación en 4 rondas). Las exploradoras lo resuelven: con 4 simulaciones baja de 0.081 a 0.039,
  cerca del azar con 16.
- **El precio de explorar.** En advección-difusión s0, las exploradoras gastaron dos rondas en
  candidatos conocidos y el resultado empeoró (2.37 contra 1.38). Hay dependencia de la trayectoria:
  cada simulación cambia el modelo y con él lo que la colmena valora después.
- **Por defecto: exploradoras = 1.** Una colmena que nunca aprende lo nuevo es peor en clínica que una
  que gasta de más en algunas rondas. Con 2 semillas no se puede decidir más. Correr 10 semillas en el
  clúster cuesta poco y lo resolvería.


---

# Resultados v0.5: colmena más robusta, menos olvido y policitemia (25 de noviembre de 2026)

42 pruebas pasan. Datos sintéticos, 2 semillas. Script: `experiments/exp_activo_colmena.py`.

## Cambios

1. **Por qué se abstenía la colmena (v0.4):** los agentes se dividían 2 contra 2. Uno tenía la memoria
   plasmodial llena (512 nodos) y todo le parecía conocido; otro no tenía memoria plasmodial y su
   distancia a vecinos no separaba lo nuevo. Ahora todos tienen memoria plasmodial, y cuando se llena
   fusiona los nodos más parecidos en vez de dejar de crecer. AUROC de novedad en advección-difusión:
   1.00, 1.00, 0.99 y 0.23; la mayoría de 3 contra 1 basta para decidir.
2. **Menos olvido:** ajuste con ancla λ Σ (w − w0)² (λ = 0.01) y repetición de 60 episodios elegidos al
   azar. En v0.4 la repetición tomaba los primeros episodios, que eran todos de un solo régimen.
3. **Policitemia como novedad difícil en sangre:** hematocrito de 0.55 a 0.70 (hiperviscosidad), visible
   en las entradas. El mapa de novedad la detecta con AUROC de 0.80 a 0.97 y el error inicial es de 2 a 3
   veces el de lo conocido.

## Ciclo de aprendizaje activo (3 rondas, hasta 4 simulaciones por ronda)

| Dominio | Semilla | Estrategia | Simulaciones | Nuevas | Nuevo: escalares | Nuevo: campos | Conocido: campos |
|---|---|---|---|---|---|---|---|
| Advección-difusión | 0 | Inicial | — | — | 0.867 | 4.75 | 0.543 |
| | | Aleatoria | 12 | 2 | 0.756 | 2.96 | 0.461 |
| | | Promedio + ancla | 12 | 12 | 0.309 | 1.37 | 0.483 |
| | | Promedio sin ancla | 12 | 12 | **0.279** | **1.36** | 0.515 |
| | | Colmena + ancla | **5** | 5 | 0.443 | 1.58 | 0.475 |
| Advección-difusión | 1 | Inicial | — | — | 0.687 | 5.35 | 0.552 |
| | | Aleatoria | 12 | 3 | 0.633 | 3.83 | 0.474 |
| | | Promedio + ancla | 12 | 12 | 0.284 | 1.39 | 0.485 |
| | | Promedio sin ancla | 12 | 11 | **0.280** | **1.29** | 0.511 |
| | | Colmena + ancla | **4** | 4 | 0.455 | 2.72 | 0.483 |
| Sangre (policitemia) | 0 | Inicial | — | — | 0.048 | 0.149 | 0.076 |
| | | Aleatoria | 12 | 2 | 0.033 | 0.103 | 0.059 |
| | | Promedio + ancla | 12 | 8 | **0.028** | **0.091** | 0.060 |
| | | Promedio sin ancla | 12 | 12 | 0.033 | 0.091 | 0.067 |
| | | Colmena + ancla | **3** | 3 | 0.034 | 0.121 | 0.059 |
| Sangre (policitemia) | 1 | Inicial | — | — | 0.097 | 0.186 | 0.077 |
| | | Aleatoria | 12 | 3 | 0.043 | 0.111 | 0.064 |
| | | Promedio + ancla | 12 | 6 | 0.035 | 0.110 | 0.062 |
| | | Promedio sin ancla | 12 | 5 | **0.034** | **0.109** | 0.069 |
| | | Colmena + ancla | 1 | 0 | 0.077 | 0.159 | 0.061 |

**Lectura.**
- **Elegir lo nuevo funciona en los dos dominios.** Con policitemia, el promedio de novedad baja el error
  escalar en lo nuevo de 0.048-0.097 a 0.028-0.035, casi al nivel de lo conocido; al azar, a 0.033-0.043.
- **El ancla reduce el olvido.** El error de campos en lo conocido mejora en vez de empeorar (advección-
  difusión: 0.54-0.55 → 0.48; en v0.4 subía a 0.65-0.72). Sin ancla, 0.51. El costo es pequeño en lo
  nuevo (escalares 0.309 frente a 0.279 en una semilla).
- **La colmena ya decide, pero para demasiado pronto.** Elige casi siempre casos nuevos y en
  advección-difusión logra cerca del 85 % de la mejora con 5 simulaciones en vez de 12 (semilla 0).
  Pero en cuanto su memoria registra los primeros casos nuevos, ese tipo deja de parecerle nuevo
  aunque el modelo todavía lo prediga mal. En sangre, semilla 1, paró tras una sola simulación.
- **Lección:** novedad no es lo mismo que error. La regla de parada debe combinar novedad con
  inspección del sitio (el error en los casos recién simulados), como una abeja que vuelve a evaluar
  el sitio antes de dejar de bailar.

---

# Resultados v0.4: qué simular después, decidido por la colmena (25 de noviembre de 2026)

41 pruebas pasan. Datos sintéticos, 2 semillas. Script: `experiments/exp_activo_colmena.py`.

## Hallazgo 1: el desacuerdo entre expertos no sirve como valor; la memoria plasmodial sí

Para elegir qué simular, cada agente necesita estimar el valor de un candidato con un criterio
común. Probamos dos señales para distinguir candidatos nuevos de conocidos (AUROC por agente):

| Señal | Advección-difusión (alta frecuencia) | Sangre (D = 3-5.5 μm) |
|---|---|---|
| Desacuerdo entre los expertos del agente | 0.00-0.46 | 0.11-0.73 |
| Novedad de la memoria plasmodial | **1.00** | **0.80** |
| Distancia a 5 vecinos (estado global) | 0.30-0.73 | 0.99-1.00 |

Los expertos coinciden con exceso de confianza fuera de distribución: los modos de alta frecuencia
decaen casi a cero y todos predicen "casi nada". La memoria plasmodial sí sabe qué regiones ya
recorrió. `NoveltyValue` usa esa novedad (o la distancia a vecinos si el agente no tiene memoria
plasmodial) en una escala absoluta: lo típico vale ≈ 0.02 y lo nuevo se acerca a 1.

## Hallazgo 2: con muchas opciones igual de buenas, la colmena se traba

Con 6 u 8 candidatos casi igual de valiosos, la inhibición cruzada suprime a todos y solo
se compromete el 8-12 % de las exploradoras; con 2 o 3 decide. Las abejas evitan esto porque
descubren pocos sitios a la vez. Ahora la colmena decide entre las 3 mejores de cada turno.

## Ciclo de aprendizaje activo: 3 rondas, hasta 4 simulaciones por ronda

30 candidatos por ronda (24 conocidos, 6 nuevos). Error medio de los 4 agentes con 2 ejemplos de
contexto, después de la última ronda.

| Dominio | Semilla | Estrategia | Simulaciones | Nuevas | Campos, nuevo | Escalares, nuevo | Campos, conocido |
|---|---|---|---|---|---|---|---|
| Advección-difusión | 0 | Inicial | — | — | 5.18 | 0.77 | 0.53 |
| Advección-difusión | 0 | Aleatoria | 12 | 2 | 3.64 | 0.73 | 0.50 |
| Advección-difusión | 0 | Promedio de novedad | 12 | 12 | **1.65** | **0.28** | 0.65 |
| Advección-difusión | 0 | Colmena | 0 | 0 | 5.18 | 0.77 | 0.53 |
| Advección-difusión | 1 | Inicial | — | — | 5.93 | 0.66 | 0.56 |
| Advección-difusión | 1 | Aleatoria | 12 | 3 | 3.29 | 0.61 | 0.62 |
| Advección-difusión | 1 | Promedio de novedad | 12 | 12 | **1.13** | **0.25** | 0.72 |
| Advección-difusión | 1 | Colmena | **4** | 4 | 1.29 | 0.39 | 0.74 |
| Sangre | 0 | Aleatoria | 12 | 2 | 0.079 | 0.029 | 0.071 |
| Sangre | 0 | Promedio de novedad | 12 | 11 | 0.085 | 0.035 | 0.069 |
| Sangre | 0 | Colmena | 8 | 7 | 0.073 | 0.040 | 0.075 |
| Sangre | 1 | Aleatoria | 12 | 3 | 0.071 | 0.035 | 0.069 |
| Sangre | 1 | Promedio de novedad | 12 | 12 | 0.071 | 0.033 | 0.091 |
| Sangre | 1 | Colmena | 9 | 8 | 0.069 | 0.038 | 0.078 |

**Lectura.**
- **Elegir por novedad funciona.** En advección-difusión, simular lo nuevo baja el error en
  condiciones nuevas de 5.2-5.9 a 1.1-1.6; al azar, con el mismo presupuesto, solo a 3.3-3.6.
  El precio es algo de olvido en lo conocido (campos 0.53-0.56 → 0.65-0.72).
- **La colmena puede ahorrar cómputo.** En la semilla 1 logró casi toda la mejora (1.29 frente a 1.13)
  con 4 simulaciones en vez de 12 y luego decidió parar: tras consolidar su memoria, lo nuevo ya no
  le parecía nuevo. En la semilla 0 se abstuvo desde el inicio y no aprendió nada: el umbral de
  valor todavía no es robusto.
- **En sangre la elección importa poco:** el modelo ya extrapola bien a tubos de 3-5.5 μm, y las
  tres estrategias terminan con errores similares.

## Qué sigue

1. Hacer robusto el umbral de valor de la colmena (evitar la abstención total de la semilla 0),
   por ejemplo calibrando q90 con candidatos y no solo con validación.
2. Reducir el olvido de lo conocido al aprender lo nuevo (más repetición o consolidación de memoria).
3. Probar en un caso donde lo nuevo sea difícil en sangre (por ejemplo, otra enfermedad).

---

# Resultados v0.3: memoria indexada por episodio, colmena calibrada y diversa (25 de noviembre de 2026)

Mismos protocolos que v0.2 (abajo). 38 pruebas pasan. Datos sintéticos; 3 semillas en F, 2 en G.

## F (v0.3). Pocos ejemplos con memoria de largo plazo indexada por episodio

| Dominio | Variante | Escalares, k = 5 | Campos, k = 5 | Cambio frente a v0.2 |
|---|---|---|---|---|
| Advección-difusión | Memoria completa | 0.105 ± 0.024 | 0.557 ± 0.034 | Mejora (v0.2: 0.129 y 0.644); escalares al nivel del oráculo (0.100) |
| Advección-difusión | Memoria episódica | 0.118 ± 0.019 | **0.489 ± 0.039** | Sigue siendo la mejor en campos |
| Advección-difusión | Sin memoria | 0.131 ± 0.025 | 0.661 ± 0.025 | — |
| Sangre | Memoria completa | 0.017 ± 0.007 | 0.051 ± 0.005 | Igual o algo peor (v0.2: 0.013), dentro del ruido |
| Sangre | Ajuste fino (gradiente) | **0.0097 ± 0.0007** | **0.024 ± 0.001** | — |
| Sangre | Sin memoria | 0.029 ± 0.001 | 0.061 ± 0.016 | — |

**Lectura.** Indexar las memorias de largo plazo por episodio arregla el problema de v0.2 en
advección-difusión: la memoria completa ya no estorba y sus escalares igualan al oráculo. En
sangre no aporta; ahí la memoria completa reduce el error a la mitad respecto a no tener memoria,
pero el ajuste fino con 5 ejemplos sigue siendo mejor.

## G (v0.3). Colmena con quórum calibrado (cobertura objetivo 80 %), diversa frente a homogénea

Error relativo a la tolerancia de la colmena. "Fuera" = régimen extremo (advección-difusión) o
geometría nueva con D = 3-5.5 μm (sangre).

| Dominio | Semilla | Colmena | Regla | Cobertura | Error aceptadas | Aceptadas dentro | Aceptadas fuera |
|---|---|---|---|---|---|---|---|
| Advección-difusión | 0 | Diversa | Inspección + quórum | 0.38 | 0.78 | 0.76 | **0.01** |
| Advección-difusión | 0 | Diversa | Promedio ponderado | 0.40 | 0.83 | 0.80 | 0.00 |
| Advección-difusión | 0 | Diversa | Solo acuerdo | 0.51 | 1.23 | 0.83 | 0.19 |
| Advección-difusión | 0 | Homogénea | Inspección + quórum | 0.39 | 0.91 | 0.71 | 0.08 |
| Advección-difusión | 1 | Diversa | Inspección + quórum | 0.40 | 0.88 | 0.74 | **0.06** |
| Advección-difusión | 1 | Diversa | Promedio ponderado | 0.28 | 0.82 | 0.55 | 0.00 |
| Advección-difusión | 1 | Homogénea | Inspección + quórum | 0.52 | 0.93 | 0.86 | 0.17 |
| Sangre | 0 | Diversa | Inspección + quórum | 0.82 | 0.43 | 0.87 | 0.78 |
| Sangre | 0 | Diversa | Promedio ponderado | 0.90 | 0.36 | 0.85 | 0.95 |
| Sangre | 0 | Homogénea | Inspección + quórum | 0.48 | 0.73 | 0.71 | 0.24 |
| Sangre | 1 | Diversa | Inspección + quórum | 0.79 | 0.63 | 0.76 | 0.81 |
| Sangre | 1 | Diversa | Promedio ponderado | 0.75 | 0.54 | 0.75 | 0.75 |
| Sangre | 1 | Homogénea | Inspección + quórum | 0.80 | 0.63 | 0.83 | 0.78 |

**Lectura.**
- **El quórum calibrado funciona:** la aceptación dentro de distribución queda entre 71 % y 87 %,
  cerca del objetivo de 80 % (en v0.2 el quórum fijo aceptaba entre 3 % y 23 %).
- **La inspección del sitio sigue siendo lo decisivo:** frente a "solo acuerdo", reduce el error en lo
  aceptado (0.78-0.88 frente a 1.13-1.23) y casi elimina lo fuera de distribución en advección-difusión.
- **La diversidad ayuda en advección-difusión** (fuera aceptadas: 1-6 % frente a 8-17 % de la
  homogénea). En sangre el efecto es mixto: la colmena diversa con dos simuladores es mucho mejor en
  la semilla 0 (error 0.43 frente a 0.73) e igual en la 1.
- **La geometría nueva en sangre se acepta** (75-81 %) y sin mucho más error: el modelo extrapola
  razonablemente a tubos de 3-5.5 μm, así que rechazarla no sería lo correcto aquí.
- **La colmena no le gana al promedio ponderado con la misma señal.** Su valor es la abstención
  calibrada y el marco de decisión; la precisión es similar.
- **La elección del siguiente experimento sigue sin funcionar:** la colmena se abstiene en 9-10 de 10
  rondas (los agentes no coinciden en qué candidato es más valioso) y el promedio elige la geometría
  nueva 30 % de las veces (azar: 20 %). Hace falta una señal de valor común, por ejemplo la ganancia
  de información esperada sobre los parámetros ocultos.

---

# Resultados v0.2: marco general con memoria y colmena (25 de noviembre de 2026)

Datos sintéticos, CPU de 2 núcleos, 3 semillas (2 en la colmena). Scripts en `experiments/`;
números en `results/central_fewshot_*.json` y `results/colmena_s*.json`. 35 pruebas pasan.

## F. Adaptación con pocos ejemplos (memoria), episodios nuevos de un régimen intermedio

Cada episodio de prueba (un paciente o un fluido nuevo) tiene parámetros ocultos. Se dan k
ejemplos etiquetados del mismo episodio y se mide el error en los demás. "Ajuste fino" entrena
una copia del modelo sin memoria con esos k ejemplos (30 pasos de gradiente por episodio).

**Sangre** (entrenado con sano y DT2, prueba en prediabetes). Error escalar (log η y δ/R):

| Variante | k = 0 | k = 2 | k = 5 | Campos, k = 5 |
|---|---|---|---|---|
| Sin memoria | 0.029 ± 0.002 | 0.029 ± 0.002 | 0.029 ± 0.001 | 0.061 ± 0.016 |
| Ajuste fino (gradiente) | — | 0.020 ± 0.001 | **0.0097 ± 0.0007** | **0.024 ± 0.001** |
| Memoria episódica | 0.037 ± 0.018 | 0.039 ± 0.014 | 0.039 ± 0.014 | 0.057 ± 0.006 |
| Memoria completa | 0.031 ± 0.010 | **0.014 ± 0.003** | 0.013 ± 0.004 | 0.048 ± 0.010 |
| Oráculo (ve θ) | 0.007 ± 0.002 | | | 0.039 ± 0.004 |

**Advección-difusión** (entrenado con difusivo y advectivo, prueba en mixto):

| Variante | Escalares, k = 5 | Campos, k = 0 | Campos, k = 5 |
|---|---|---|---|
| Sin memoria | 0.131 ± 0.025 | 0.673 ± 0.026 | 0.661 ± 0.025 |
| Ajuste fino (gradiente) | 0.136 ± 0.003 | | 0.664 ± 0.021 |
| Memoria episódica | **0.103 ± 0.004** | 0.630 ± 0.014 | **0.520 ± 0.031** |
| Memoria completa | 0.129 ± 0.062 | 0.688 ± 0.036 | 0.644 ± 0.023 |
| Oráculo (ve κ y c) | 0.100 ± 0.009 | 0.470 ± 0.068 | 0.458 ± 0.065 |

**Lectura.**
- La memoria permite adaptarse sin reentrenar. En sangre, con 2 ejemplos la memoria completa
  reduce el error escalar a la mitad (0.029 → 0.014) y supera al ajuste fino con 2 ejemplos (0.020).
  Con 5 ejemplos, el ajuste fino gana (0.0097 frente a 0.013) y también en campos.
- En advección-difusión, la memoria episódica es la mejor variante: con 5 ejemplos su error escalar
  (0.103) iguala al del oráculo (0.100) y reduce el error de campos de 0.66 a 0.52. El ajuste fino no
  ayuda aquí.
- La memoria completa (con las memorias de largo plazo) ayuda en sangre pero no en advección-difusión,
  donde añade varianza. Las memorias de largo plazo guardan regularidades de la población; no
  distinguen episodios cuyos parámetros ocultos no se ven en las entradas.

## G. Colmena de 4 modelos (advección-difusión, fuera de distribución = régimen extremo)

| Semilla | Regla | Cobertura | Error en aceptadas | Aceptadas dentro | Aceptadas fuera |
|---|---|---|---|---|---|
| 0 | Colmena (solo acuerdo) | 0.68 | 1.51 | 0.79 | 0.56 |
| 0 | Promedio, misma cobertura | 0.68 | 1.48 | 0.78 | 0.57 |
| 0 | **Colmena con inspección del contexto** | 0.23 | 0.61 | 0.45 | **0.00** |
| 0 | Promedio ponderado con la misma señal | 0.23 | **0.58** | 0.45 | 0.00 |
| 1 | Colmena (solo acuerdo) | 0.13 | 1.86 | 0.16 | 0.11 |
| 1 | Promedio, misma cobertura | 0.13 | 0.89 | 0.23 | 0.03 |
| 1 | **Colmena con inspección del contexto** | 0.03 | **0.70** | 0.05 | 0.01 |
| 1 | Promedio ponderado con la misma señal | 0.05 | 0.83 | 0.10 | 0.00 |

Errores relativos a la tolerancia de la colmena (error típico en validación × 2).

**Lectura.**
- **El acuerdo solo no basta:** los cuatro agentes se equivocan juntos fuera de distribución
  (pensamiento de grupo) y la colmena acepta más de la mitad de esos casos.
- **La novedad de la memoria no detecta lo nuevo aquí** (AUROC 0.44 a 0.50): un fluido extremo se ve
  igual en las entradas; solo difiere en sus parámetros ocultos.
- **Inspeccionar el sitio sí funciona:** cada agente predice los ejemplos etiquetados del contexto y,
  si falla, baja su voto. Ese error detecta lo fuera de distribución con AUROC de 0.81 a 1.0 en 7 de 8
  agentes. Con esa señal, la colmena rechaza casi todo lo fuera de distribución y el error en lo
  aceptado baja de 1.5 a 0.6-0.7.
- **La ganancia viene de la señal, no de la regla de las abejas:** un promedio ponderado con la misma
  señal logra lo mismo en una semilla; la colmena gana en la otra. Y la colmena es muy conservadora
  (acepta 3-23 %): hay que calibrar el quórum.
- **Elegir el siguiente experimento no funcionó en este dominio:** sin etiquetas, los candidatos
  nuevos no se distinguen por sus entradas. La selección por colmena necesita un dominio donde la
  novedad sea visible en las entradas (por ejemplo, geometrías nuevas).

## Qué sigue (v0.2)

1. Calibrar el quórum de la colmena para una cobertura objetivo (por ejemplo 80 %).
2. Diversidad real entre agentes: simuladores distintos (Mirheo frente a HemoCell), datos distintos.
3. Memorias de largo plazo indexadas por episodio (no solo por entrada) para que distingan pacientes.
4. Repetir F y G con 5 semillas y en datos DPD reales.

---

# Resultados v0.1 con datos sintéticos (24 de noviembre de 2026)

Todos los números salen de `results/*.json` y se reproducen con los scripts de `experiments/`.
CPU de 2 núcleos; cada experimento tarda de 1 a 6 minutos. **Son datos sintéticos 2D, no DPD.**
Media ± desviación estándar entre semillas.

## Garantías matemáticas (18 pruebas, `tests/test_garantias.py`): todas pasan

| Garantía | Resultado |
|---|---|
| Prop. 1: la energía de Hopfield decrece en cada paso | Sí, 5 semillas × 30 pasos |
| Prop. 2: V(n) de Lotka-Volterra decrece | Sí, con dt = 0.05 y con el dt = 0.2 del entrenamiento (50 comunidades) |
| Prop. 3: disipación ≥ 0, Φ convexa, η_rel ≥ 1, curva de flujo monótona | Sí |
| GENERIC: L antisimétrica, M simétrica PSD, L∇S = 0, M∇E = 0, dE/dt = 0, dS/dt ≥ 0 | Sí |
| Red microvascular: conservación de plasma y glóbulos rojos | Residuo máximo ≈ 1e-12 (precisión de máquina) |
| Viscosidad del plasma monótona por componente; datos faltantes sin imputar | Sí |

## B. Aprendizaje continuo: sano → prediabetes → DT2 (3 semillas)

Error total (campos + log η + δ/R) en cada tarea después de cada etapa. Ambos modelos reciben la
misma repetición (40 muestras por tarea anterior).

| Modelo | Después de | Sano | Prediabetes | DT2 |
|---|---|---|---|---|
| EHO completo | sano | 0.237 ± 0.158 | 0.257 ± 0.180 | 0.301 ± 0.198 |
| EHO completo | prediabetes | 0.073 ± 0.020 | 0.074 ± 0.018 | 0.089 ± 0.018 |
| EHO completo | DT2 | **0.058 ± 0.016** | **0.057 ± 0.013** | **0.054 ± 0.016** |
| Sin ecología | sano | 0.130 ± 0.048 | 0.141 ± 0.031 | 0.162 ± 0.014 |
| Sin ecología | prediabetes | 0.068 ± 0.007 | 0.067 ± 0.008 | 0.082 ± 0.013 |
| Sin ecología | DT2 | 0.091 ± 0.028 | 0.087 ± 0.033 | 0.080 ± 0.023 |

**Lectura.** Al final de la secuencia, el EHO con ecología tiene entre 30 % y 35 % menos error. Sin ecología,
el error en sano sube de 0.068 a 0.091 al entrenar con DT2 (olvido); con ecología sigue bajando.
Punto débil: en la primera etapa el EHO completo es más lento e inestable (0.237 ± 0.158), porque
las primeras extinciones e invasiones perturban el entrenamiento cuando aún hay pocos datos.

## A. Tarea estática (3 semillas)

Error en prueba (600 muestras mezcladas). Campos = L2 relativo de velocidad y φ.

| n entrenamiento | Modelo | Campos | log η (MAE) | δ/R (MAE) |
|---|---|---|---|---|
| 150 | EHO completo | 0.062 ± 0.012 | 0.020 ± 0.004 | 0.0083 ± 0.0015 |
| 150 | EHO sin memoria | **0.046 ± 0.007** | 0.019 ± 0.008 | 0.011 ± 0.002 |
| 150 | EHO sin ecología | 0.077 ± 0.025 | 0.031 ± 0.014 | 0.016 ± 0.012 |
| 150 | MLP base | 0.092 ± 0.001 | **0.008 ± 0.001** | **0.0043 ± 0.0003** |
| 600 | EHO completo | 0.049 ± 0.009 | 0.015 ± 0.005 | 0.0063 ± 0.0017 |
| 600 | EHO sin memoria | **0.039 ± 0.010** | 0.022 ± 0.012 | 0.017 ± 0.017 |
| 600 | EHO sin ecología | 0.048 ± 0.004 | 0.016 ± 0.004 | 0.0069 ± 0.0008 |
| 600 | MLP base | 0.085 ± 0.003 | **0.010 ± 0.003** | 0.0058 ± 0.0029 |

**Lectura.** Las variantes del EHO predicen los campos con entre 45 % y 55 % del error del MLP. En los
escalares gana el MLP, porque aquí son funciones suaves de 7 entradas. La memoria calibrada reduce
el error escalar y su variación (log η a 600: 0.015 ± 0.005 frente a 0.022 ± 0.012 sin memoria), pero
usa el 20 % de los datos para calibrar y eso cuesta precisión en campos.

## C. Red microvascular con la viscosidad aprendida

Árbol de 4 niveles (16 ramas terminales), misma caída de presión.

| | Sano | DT2 |
|---|---|---|
| Flujo total (unidades arbitrarias) | 561.7 | 479.5 |
| Caída de flujo de DT2 frente a sano | | 14.6 % |
| Coeficiente de variación de la perfusión terminal | 0.186 | 0.185 |
| Residuo máximo de masa / de glóbulos | 7e-13 / 1e-14 | 1e-12 / 0 |

La heterogeneidad no cambia porque la corrección neuronal de separación de fases aún no está
entrenada (falta el dataset de bifurcaciones resueltas célula a célula).

## D. Inferencia inversa por flow matching (150 pacientes sintéticos)

El EHO es el simulador para entrenar la posterior; se evalúa con observaciones del simulador
"verdadero". Incluye la discrepancia del modelo (sesgo medio + varianza) medida en 500 casos.

| Parámetro | Cobertura del intervalo 90 % | Error de la mediana | Ancho del intervalo | Ancho de la previa |
|---|---|---|---|---|
| Rigidez s | 95 % | 0.029 | 0.15 | 0.80 |
| Agregación a | 98 % | 0.105 | 0.54 | 0.80 |
| Déficit de volumen v | 94 % | 0.123 | 0.52 | 0.71 |
| Factor de plasma p | 87 % | 0.153 | 0.57 | 0.70 |

En una corrida previa sin la corrección de discrepancia, la cobertura de la rigidez fue 68 % a 71 %.
El parámetro p no afecta la viscosidad relativa en estos datos y su posterior queda cerca de la previa.

## E. Qué simular después (2 semillas, 120 muestras iniciales + 3 rondas de 60)

| Estrategia | Costo DPD relativo | Campos | log η | δ/R |
|---|---|---|---|---|
| Aleatoria | 626 | 0.061 | **0.022** | **0.0065** |
| Adquisición (novedad + desacuerdo)/costo | **286** | **0.058** | 0.025 | 0.0084 |
| Política de refuerzo (REINFORCE) | **279** | 0.094 | 0.025 | 0.012 |

La adquisición logra un error similar con el 46 % del cómputo. La política de refuerzo,
simplificada, todavía no supera a la regla fija. Con 2 semillas el resultado es indicativo.

## Revisión del código (24 de noviembre)

Errores encontrados y corregidos antes de esta corrida:

1. Al entrenar a un mutante, el optimizador movía también las claves de los expertos residentes y el
   centro del nicho se actualizaba con muestras sesgadas. Ahora solo se mueven el mutante y su clave.
2. La regla de extinción no extinguía a nadie si quedaban menos de 2 especies. Ahora sobreviven las 2
   más abundantes.
3. En el aprendizaje activo, la novedad podía ser negativa y al dividirla entre el costo se preferían
   simulaciones caras. Ahora se desplaza a valores positivos.

Pendientes conocidos (no son errores, son partes sin implementar):

- La memoria externa no entra en la energía de Hopfield (solo en la lectura y la novedad).
- Los fósiles se guardan, pero aún no se recuperan como semilla de mutantes.
- La red microvascular no es diferenciable de extremo a extremo (la separación de fases pasa por
  conversiones de tipo); falta la diferenciación implícita.
- El codificador del panel sanguíneo, la viscosidad del plasma y la celda GENERIC están probados, pero
  no conectados al entrenamiento del EHO.

## Qué sigue

1. Reemplazar los datos sintéticos por DPD (Mirheo/LAMMPS) con `eho/data/dpd_io.py`.
2. Un periodo de calentamiento más largo en la primera tarea, para evitar la inestabilidad inicial.
3. Probar la ecología con un cambio de distribución más fuerte: bifurcaciones o sepsis con leucocitos.
4. Entrenar la separación de fases con simulaciones de bifurcación.
5. Sustituir REINFORCE por DAD o RL-DAD y penalizar la falta de cobertura del espacio de diseño.
6. Cinco semillas o más antes de reportar cualquier cifra en un artículo.
