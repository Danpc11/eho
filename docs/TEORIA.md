# Teoría del sistema (v0.10.4)

Este documento reúne la matemática de lo que hace el repositorio, en el orden en que se usa: un
**predictor base** aprende la física de muchos pacientes; una **memoria bayesiana** lo personaliza con
pocas mediciones de un paciente nuevo; un **certificado** decide cuándo confiar en la predicción con una
garantía estadística; un **centinela** avisa cuando el paciente no se parece a nada conocido. Para cada
pieza se dice qué está demostrado (y probado en `tests/`), qué solo está medido en datos, y qué no se sabe.

Notación. Un *episodio* es un paciente (o un fluido, o un material) con parámetros ocultos θ_p que no se
observan. Una *condición* x es lo que se controla al medir (tasa de corte, diámetro, tiempo, condición
inicial). De cada condición se observan **escalares** y ∈ R^D (p. ej. log-viscosidad relativa, espesor
de la capa libre de células) y **campos** f ∈ R^{N×F} (un valor por punto de malla o partícula). Del
paciente nuevo se tienen k mediciones etiquetadas, el **contexto** C = {(x_i, y_i, f_i)}_{i=1..k}, y se
quiere predecir en condiciones x* no medidas.

---

## 1. Predictor base

Cualquier operador neuronal que, dado x, prediga μ(x) (escalares) y μ_f(x) (campos) y exponga rasgos
internos: un vector global h(x) y rasgos por punto t_n(x). Implementados (`eho/central.py`,
`eho/operadores.py`): el EHO, FNO, DeepONet, Transolver y un MLP por punto. En `Gemelo` el predictor base
es un **ensamble de A agentes**; μ es la media y Var_a[μ_a(x)] el desacuerdo entre ellos.

### 1.1 El EHO (EcoHopfield Operator)

1. **Rebanado físico** (`slicing.py`): N partículas → M estados físicos con pesos suaves, costo O(N·M·d)
   (como Transolver, sin atención entre rebanadas).
2. **Núcleo de Hopfield con energía** (`hopfield.py`): g = ∇L(z) con L convexa (normalización de capa
   con γ > 0), E = E_atención + E_memoria, y T pasos z ← z − α ∂E/∂g con pesos compartidos.
   *Proposición 1 (probada):* E no crece a lo largo de la dinámica, porque el jacobiano de g es simétrico
   y semidefinido positivo.
3. **Ecología de expertos** (`ecology.py`): cada experto j tiene un nicho por afinidad
   π_j ∝ exp(β⟨k_j, ḡ⟩) y una abundancia n_j que sigue Lotka-Volterra,
   dn_j/dt = n_j (r_j − Σ_l α_jl n_l). Con α simétrica, V(n) = −r·n + ½ nᵀAn es función de Lyapunov
   (*Proposición 2, probada*). Un experto se extingue si n_j < ε sostenidamente; un mutante entra solo si
   su aptitud de invasión Λ = r' − Σ_l α n*_l es positiva.
4. **Cierre termodinámico** (`thermo.py`): se aprende una curva de flujo τ(γ̇) ≥ 0 monótona, y el
   potencial de disipación ψ = ∫τ es convexo por construcción: disipación ≥ 0 y η_rel = 1 + τ/γ̇ ≥ 1
   (*Proposición 3, probada*).

**Lo que dicen los datos (v0.10.2):** el EHO no gana en exactitud. FNO es muy superior en campos sobre
malla regular, y el núcleo de Hopfield no se distingue de la atención convencional. Por eso el artículo
se centra en la capa de memoria, que funciona sobre cualquier predictor (§2), y el EHO queda como un
predictor base más.

---

## 2. Memoria bayesiana de bajo rango (`eho/memoria_bayes.py`)

### 2.1 Modelo

Lo que distingue a un paciente de otro se resume en un estado latente z_p ∈ R^r (r pequeño, 3-4):

    y(x)    = μ(x)    + J(x) z_p    + ε,       ε ~ N(0, R),     R = diag(σ²)
    f(x)_n  = μ_f(x)_n + J_f(x)_n z_p + ε_f,   ε_f ~ N(0, σ_f²)
    z_p ~ N(0, I).

J(x) ∈ R^{D×r} y J_f(x)_n ∈ R^{F×r} son **matrices de sensibilidad** que produce una red pequeña a partir
de los rasgos congelados del predictor (h(x) para escalares; t_n(x) para cada punto del campo). Todo se
expresa en residuos escalados (divididos por su desviación típica), así que el prior N(0, I) no pierde
generalidad. Las coordenadas de z no tienen significado físico (no son "rigidez" ni "agregación") sin
supervisión que las identifique.

### 2.2 Posterior cerrada

Con residuos e_i = y_i − μ(x_i) y e^f_i = f_i − μ_f(x_i) del contexto:

    Σ_k = ( I + Σ_i J_iᵀ R⁻¹ J_i  +  τ Σ_i Σ_n J_f,inᵀ J_f,in / σ_f² )⁻¹
    m_k = Σ_k ( Σ_i J_iᵀ R⁻¹ e_i  +  τ Σ_i Σ_n J_f,inᵀ e^f_in / σ_f² )

y la predictiva en una condición nueva x*:

    ŷ(x*) = μ(x*) + J* m_k,        Cov[y(x*)] = J* Σ_k J*ᵀ + R.

τ ∈ (0, 1] **atempera** la verosimilitud de los campos: los residuos de puntos vecinos están
correlacionados, y tratarlos como independientes haría la posterior demasiado segura. τ se aprende.

**Propiedades demostradas y probadas** (`tests/test_v0100.py`, `test_v0103.py`):
1. Σ_k ⪯ Σ_{k−1} en el orden de Loewner: ninguna medición aumenta la incertidumbre (dentro del modelo).
   Como τ > 0, medir también los campos la reduce todavía más: Σ(escalares + campos) ⪯ Σ(escalares).
2. La actualización recursiva tipo Kalman coincide con la fórmula por lotes y no depende del orden.
3. Sin contexto se recupera exactamente la predicción base, y el predictor no se modifica: **no hay
   reentrenamiento ni pasos de gradiente al personalizar**.

### 2.3 Cómo se aprende

J, J_f, R, σ_f y τ se ajustan con los episodios de entrenamiento, sin tocar el predictor. La pérdida es la
**verosimilitud predictiva** de las consultas de cada episodio dadas k mediciones al azar del mismo
episodio (k entre 1 y 5): se entrena exactamente la tarea que luego se usa (meta-aprendizaje; es un
proceso neuronal lineal-gaussiano sobre rasgos fijos).

### 2.4 Qué medirle a un paciente (`Gemelo.disenar_mediciones`)

En el modelo lineal-gaussiano la incertidumbre tras medir no depende del valor medido, así que se puede
elegir qué medir antes de medir:

- D-óptimo: EIG(x) = ½ log det(I + Σ^{1/2} J_xᵀ R⁻¹ J_x Σ^{1/2}) (información sobre z);
- orientado a un objetivo G (las condiciones x* que interesan, J_G = J(x*)):
  Δ_G(x) = tr[ J_G Σ J_xᵀ (J_x Σ J_xᵀ + R)⁻¹ J_x Σ J_Gᵀ ] (reducción de varianza de G),
  con adquisición Δ_G(x) / C(x)^λ si cada medición tiene costo C.

### 2.5 Límites

Es un modelo lineal-gaussiano sobre rasgos aprendidos. Σ mide la incertidumbre **dentro del modelo**: si
el paciente está fuera de lo que el predictor conoce, la posterior se encoge igual y la incertidumbre
reportada es optimista. Medido en v0.10.4: con un cambio en las entradas, los campos de la memoria se
degradan (advección-difusión). Las §4-§6 existen para eso.

---

## 3. Riesgo, fallo y tolerancia

Una predicción **falla** si su error, dividido por una tolerancia por salida t_j y promediado, supera 1:

    falla(ŷ, y) = 1[ (1/D) Σ_j |ŷ_j − y_j| / t_j > 1 ].

Criterio único para las tolerancias (propuesta v0.10.4, `configs/preregistro.yaml`):

    t_j = max( 0.25 × DE_j ,  piso de medición_j ),

con DE_j la desviación estándar poblacional de la salida j. Es una propiedad del simulador, no del modelo,
así que fijarla no mira ningún resultado. Un error de un cuarto de la dispersión deja sin explicar menos
del ~6 % de la varianza: la predicción distingue pacientes. El piso evita exigir menos error que el de la
medición con la que se comparará (en sangre: precisión de los viscosímetros, CV ≈ 1-7.5 %).

---

## 4. Abstención con garantía: Learn-then-Test (`colony.py`, `sistema_bayes.py`)

**Qué se garantiza.** Con probabilidad ≥ 1 − δ sobre el conjunto de calibración,

    P( falla | se acepta ) ≤ α           (riesgo selectivo; α = riesgo prerregistrado)

para pacientes intercambiables con los de calibración, bajo el protocolo calibrado: k mediciones de
contexto al azar del paciente y una consulta por paciente.

**Cómo** (Angelopoulos, Bates et al., 2021). Una señal de confianza a(x*) (mayor = más confiable) y una
rejilla de umbrales λ_1 > λ_2 > … **fijada con datos ajenos a la calibración** (la validación). Para
cada λ se prueba H_0: riesgo(λ) > α con el p-valor binomial exacto p(λ) = P(Bin(m, α) ≤ fallos), m =
aceptados. Se recorren los umbrales del más estricto al más permisivo y se para en el primero con p > δ
(**prueba de secuencia fija**: controla el error de familia sin corrección porque el orden se fijó antes
de ver los datos). El umbral certificado es el último aceptado; si ninguno lo es, se abstiene de todo.

Consecuencias que conviene tener presentes:
- **Tamaño mínimo.** Con cero fallos, hacen falta m ≥ ⌈log δ / log(1 − α)⌉ aceptados para certificar
  (22 con α = δ = 0.1). Si fallan muchas predicciones, hacen falta cientos de pacientes de calibración.
- **Varios protocolos.** Con un certificado por número de mediciones k, δ se reparte entre ellos (cota de
  la unión) para que todos valgan a la vez.
- **La garantía es solo para la población de calibración.** Fuera de dominio no promete nada.
- **El certificado queda ligado** a la huella SHA-256 de los agentes y de la memoria: si cualquiera cambia,
  se niega a aceptar.

**Señales de confianza para la memoria** (`SENALES`):

| Señal | a(x*) = −(1/D) Σ_j s_j(x*) / t_j, con s_j² = |
|---|---|
| `bayes` | [J* Σ_k J*ᵀ + R]_jj (incertidumbre de la posterior) |
| `bayes+ensamble` | lo anterior + Var_a[μ_a(x*)]_j (desacuerdo entre agentes) |
| `bayes+contexto` | lo anterior de `bayes` × max(1, z_C) (razón de Birge, §6.2) |
| `bayes+ensamble+contexto` | ambas cosas |

---

## 5. Centinela: ¿este paciente se parece a lo conocido? (`centinela.py`, `sistema_bayes.py`)

Un **p-valor conformal por paciente**. Con una puntuación de sorpresa S (mayor = más raro), fijada antes de
calibrar, y n pacientes de calibración conocidos:

    p = ( #{ i : S_i ≥ S } + 1 ) / ( n + 1 ),       alarma si p ≤ α_c.

**Garantía (demostrada):** si el paciente nuevo es intercambiable con los de calibración,
P(alarma) ≤ α_c. Es **marginal**: promediada sobre conjuntos de calibración. Para un conjunto fijo, la
tasa real de falsas alarmas es aleatoria, aproximadamente Beta(n + 1 − ℓ, ℓ) con ℓ = ⌊α_c(n + 1)⌋: con
n = 120 y α_c = 0.1 puede quedar entre ~0.05 y ~0.16 (comprobado en v0.10.4 con 300 particiones al azar:
media 0.099-0.103). Por eso se calibra con 300 pacientes.

Tres puntuaciones implementadas:
- **v0.8 (ACh/NE):** error del ensamble dejando una medición fuera, normalizado por la dispersión entre
  agentes más un piso (`Centinela`).
- **Bayesiana (`CentinelaBayes`):** con k mediciones de contexto, z = media sobre las demás mediciones del
  paciente de (1/D) Σ_j (y_j − ŷ_j)² / Var_j, con la predictiva posterior.
- **Del contexto (`CentinelaContexto`):** usa **solo las k mediciones que se tienen al predecir**. Cada
  una se predice con la posterior de las otras k − 1 (dejando una fuera, sin depender del orden):

      z_C = (1/k) Σ_i ½ [ (1/D) Σ_j r_ij² / v_ij  +  (1/(N F)) Σ_n r^f_in² / v^f_in ],

  con r los residuos y v las varianzas predictivas (escalares y campos). Con k = 1 se compara la medición
  con la predictiva sin contexto.

---

## 6. Regla compuesta y señal de contexto (v0.10.4)

### 6.1 Regla compuesta: centinela del contexto + certificado

Se acepta una predicción solo si **el centinela del contexto no alarma y** el apoyo supera el umbral:

    aceptar(x*) = 1[ p_C > α_c ]  ·  1[ a(x*) ≥ λ ].

**Por qué la garantía sigue valiendo.** El centinela se calibra con un tercer grupo de pacientes,
disjunto de la referencia y de la calibración del certificado, y queda congelado. Entonces
ã(x*) = a(x*) si no hay alarma y ã(x*) = −10⁹ si la hay es una función fija de cada paciente, y LTT
sobre ã es válido exactamente igual que sobre a. Para que la compuerta no se pierda, la rejilla se acota a
λ ≥ −5·10⁸ (una transformación fija de la rejilla, decidida antes de ver la calibración): ningún umbral
admite a un paciente con alarma.

### 6.2 Señal de contexto: razón de Birge

Si el modelo describe bien al paciente, cada término de z_C tiene esperanza ≈ 1 (un residuo dividido por
su varianza predictiva). Si z_C > 1, la memoria es **optimista para este paciente** y conviene inflar su
incertidumbre:

    s_j(x*)² ← s_j(x*)² · max(1, z_C).

Es la corrección clásica de un ajuste cuyo χ² por grado de libertad excede 1 (razón de Birge). No tiene
parámetros que estimar, así que no afecta la validez de LTT. `predecir_bayes` entrega la desviación ya
inflada.

**Lo que dicen los datos (piloto v0.10.4, 3 semillas):** z_C detecta muy bien a los pacientes fuera de
dominio (en sangre, la mezcla 60/20/20 pasa de riesgo 0.07 a 0.02 manteniendo 0.91 de cobertura de los
conocidos), pero no ordena los errores dentro de dominio en Burgers ni en advección-difusión (AUROC ≈
0.67-0.74). Allí los fallos vienen del error del predictor base en ciertas condiciones, no del paciente.

---

## 7. Las otras piezas (marco general)

- **Colmena** (`colony.py`): decisión colectiva de A agentes por reclutamiento proporcional al valor,
  inhibición cruzada y quórum (Seeley et al., Science 2012). *Datos:* no mejora ni la predicción ni la
  abstención frente a la media y la dispersión del ensamble.
- **Regla de parada por forrajeo** (`forrajeo.py`): teorema del valor marginal (Charnov 1976): seguir
  simulando mientras la ganancia marginal g'(n) supere la tasa media g(n)/(n + τ), con tiempo de rendición.
  *Datos:* ahorra entre un tercio y la mitad de las simulaciones cuando la reserva de casos nuevos se
  agota (1-2 semillas por dominio); la versión con ganancia medida no paró tras corregir su referencia.
- **Memoria plasmodial** (`memory/plasmodial.py`): red de conductancias tipo *Physarum*; la novedad es la
  resistencia efectiva de Kirchhoff de la consulta a tierra. *Datos:* no supera a un vecino más cercano.
- **Red microvascular** (`network.py`): Kirchhoff exacto y separación de fases de Pries; conserva plasma
  y glóbulos a precisión de máquina.

---

## 8. Qué está demostrado, qué está medido y qué no se sabe

| Afirmación | Estado |
|---|---|
| Σ_k ⪯ Σ_{k−1}; Kalman = lotes; sin contexto = base | Demostrado y probado |
| Energía de Hopfield no creciente; Lyapunov de Lotka-Volterra; disipación ≥ 0 | Demostrado y probado |
| Riesgo selectivo ≤ α con prob. ≥ 1 − δ (LTT), también con la regla compuesta | Demostrado (bajo intercambiabilidad); probado en `tests/` |
| Falsas alarmas del centinela ≤ α_c (marginal) | Demostrado; medido (0.09-0.13 con α_c = 0.1) |
| La memoria con campos es la mejor predicción con 2-5 mediciones en lo conocido | Medido, sintético, 10 semillas |
| La regla compuesta protege fuera de dominio | Medido, sintético, piloto de 3 semillas (sangre) |
| Abstención certificable en dominios de EDP con la tolerancia propuesta | No: ninguna señal basta con el EHO como base |
| Todo lo anterior con datos reales | Sin evidencia |

## Referencias

- Angelopoulos, Bates, Candès, Jordan, Lei (2021). Learn then Test: calibrating predictive algorithms to
  achieve risk control. arXiv:2110.01052.
- Vovk, Gammerman, Shafer (2005). Algorithmic Learning in a Random World (predicción conformal).
- Ramsauer et al. (2021). Hopfield Networks is All You Need. ICLR. Hoover et al. (2023). Energy Transformer.
- Wu et al. (2024). Transolver. ICML. Li et al. (2021). Fourier Neural Operator. ICLR. Lu et al. (2021). DeepONet.
- Garnelo et al. (2018). Neural Processes (memoria como inferencia sobre un latente por tarea).
- Birge (1932). The calculation of errors by the method of least squares. Phys. Rev. 40:207.
- Charnov (1976). Optimal foraging, the marginal value theorem. Theor. Popul. Biol. 9:129.
- Seeley et al. (2012). Stop signals provide cross inhibition in collective decision-making by honeybee swarms. Science.
- Pries, Neuhaus, Gaehtgens (1992). Blood viscosity in tube flow: dependence on diameter and hematocrit. Am. J. Physiol.
- Tero et al. (2010). Rules for biologically inspired adaptive network design. Science. Kramar y Alim (2021). PNAS.
