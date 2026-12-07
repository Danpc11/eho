# Theory of the system (v0.10.4; revised v0.12.2)

This document gathers the math of what the repository does, in the order in which it is used: a
**base predictor** learns the physics of many patients; a **Bayesian memory** personalizes it with
a few measurements of a new patient; a **certificate** decides when to trust the prediction with a
statistical guarantee; a **sentinel** warns when the patient does not resemble anything known. For each
component it states what is proven (and tested in `tests/`), what is only measured on data, and what is unknown.

Notation. An *episode* is a patient (or a fluid, or a material) with hidden parameters θ_p that are not
observed. A *condition* x is what is controlled when measuring (shear rate, diameter, time, initial
condition). From each condition one observes **scalars** y ∈ R^D (e.g. relative log-viscosity, thickness
of the cell-free layer) and **fields** f ∈ R^{N×F} (one value per mesh point or particle). For the
new patient there are k labeled measurements, the **context** C = {(x_i, y_i, f_i)}_{i=1..k}, and the
goal is to predict at unmeasured conditions x*.

---

## 1. Base predictor

Any neural operator that, given x, predicts μ(x) (scalars) and μ_f(x) (fields) and exposes internal
features: a global vector h(x) and per-point features t_n(x). Implemented (`eho/central.py`,
`eho/operators.py`): the EHO, FNO, DeepONet, Transolver and a per-point MLP. In `Twin` the base predictor
is an **ensemble of A agents**; μ is the mean and Var_a[μ_a(x)] the disagreement between them.

### 1.1 The EHO (EcoHopfield Operator)

1. **Physical slicing** (`slicing.py`): N particles → M physical states with soft weights, cost O(N·M·d)
   (like Transolver, without attention between slices).
2. **Hopfield core with energy** (`hopfield.py`): g = ∇L(z) with convex L (layer normalization
   with γ > 0), E = E_attention + E_memory, and T steps z ← z − α ∂E/∂g with shared weights.
   *Proposition 1 (proven, v0.12.2 wording).* (a) **Continuous time.** Along ż = −∂E/∂g,
   dE/dt = −(∂E/∂g)ᵀ J_g (∂E/∂g) ≤ 0, because the Jacobian J_g of g = ∇L is symmetric positive semidefinite.
   (b) **Discrete steps.** For the update z ← z − α ∂E/∂g the first-order change is the same non-positive term
   times α, but a FIXED α gives no guarantee: descent needs α below a bound that depends on the local
   curvature of E∘g, and that bound has no uniform positive value (J_g has null directions). The code
   distinguishes the two modes (`EnergyHopfieldCore.step_mode`): with `"fixed"` (training, and the default
   evaluation) descent is not guaranteed and is only measured; with `"armijo"` (evaluation only) every step is
   backtracked until E_{t+1} ≤ E_t, so non-increasing energy holds by construction for every sample.
3. **Ecology of experts** (`ecology.py`): each expert j has an affinity niche
   π_j ∝ exp(β⟨k_j, ḡ⟩) and an abundance n_j that follows Lotka-Volterra,
   dn_j/dt = n_j (r_j − Σ_l α_jl n_l). With symmetric α, V(n) = −r·n + ½ nᵀAn is a Lyapunov function
   (*Proposition 2, proven*). An expert goes extinct if n_j < ε persistently; a mutant enters only if
   its invasion fitness Λ = r' − Σ_l α n*_l is positive.
4. **Thermodynamic closure** (`thermo.py`): a monotone flow curve τ(γ̇) ≥ 0 is learned, and the
   dissipation potential ψ = ∫τ is convex by construction: dissipation ≥ 0 and η_rel = 1 + τ/γ̇ ≥ 1
   (*Proposition 3, proven*).

**What the data say (v0.10.2):** the EHO does not win on accuracy. FNO is far better on fields on a
regular mesh, and the Hopfield core cannot be distinguished from conventional attention. That is why the paper
focuses on the memory layer, which works on top of any predictor (§2), and the EHO becomes just another
base predictor.

---

## 2. Low-rank Bayesian memory (`eho/bayes_memory.py`)

### 2.1 Model

What distinguishes one patient from another is summarized in a latent state z_p ∈ R^r (small r, 3-4):

    y(x)    = μ(x)    + J(x) z_p    + ε,       ε ~ N(0, R),     R = diag(σ²)
    f(x)_n  = μ_f(x)_n + J_f(x)_n z_p + ε_f,   ε_f ~ N(0, σ_f²)
    z_p ~ N(0, I).

J(x) ∈ R^{D×r} and J_f(x)_n ∈ R^{F×r} are **sensitivity matrices** produced by a small network from
the frozen features of the predictor (h(x) for scalars; t_n(x) for each point of the field). Everything is
expressed in scaled residuals (divided by their standard deviation), so the prior N(0, I) loses no
generality. The coordinates of z have no physical meaning (they are not "stiffness" or "aggregation") without
supervision that identifies them.

### 2.2 Closed-form posterior

With context residuals e_i = y_i − μ(x_i) and e^f_i = f_i − μ_f(x_i):

    Σ_k = ( I + Σ_i J_iᵀ R⁻¹ J_i  +  τ Σ_i Σ_n J_f,inᵀ J_f,in / σ_f² )⁻¹
    m_k = Σ_k ( Σ_i J_iᵀ R⁻¹ e_i  +  τ Σ_i Σ_n J_f,inᵀ e^f_in / σ_f² )

and the predictive at a new condition x*:

    ŷ(x*) = μ(x*) + J* m_k,        Cov[y(x*)] = J* Σ_k J*ᵀ + R.

τ ∈ (0, 1] **tempers** the field likelihood: the residuals of neighboring points are
correlated, and treating them as independent would make the posterior overconfident. τ is learned.

**Observation model (v0.12.2).** The formula above treats the scalars and the field points of one context
measurement as *independent* observations of z. That is the preregistered model, and it is right when the
scalars are measured separately (in blood: viscosity and cell-free layer). In glucose it is not: the 2-h value
and the 0-2 h iAUC are computed from the SAME monitored curve, so their information is already in the curve and
the formula counts it twice. τ only tempers the correlation between curve points; it does not represent that the
scalars are functions of the curve, and the posterior can be too narrow. `observation="curve"`
(`BayesianFieldMemory.posterior_fields`, `fit_bayes_field_memory`, `Twin.fit_bayesian_memory`) states what
each context row observed:

    curve measured       the row contributes  τ Σ_n J_f,inᵀ J_f,in / σ_f²  only (its scalars add nothing);
    only a scalar read   the row contributes  J_iᵀ R⁻¹ J_i  (a separate measurement, with its own error R).

*Decisive check (`tests/test_v0122_theory.py`).* Give the memory a curve, then add the 2-h value read off that
curve: under `"curve"` the posterior covariance is identical; under `"independent"` it shrinks (double counting).
A separate 2-h reading without a curve does shrink it. What `"curve"` does not yet do is derive the predicted
scalars from the predicted curve: the scalar head J_s and the field head J_f are still learned separately, so the
intervals for glucose and iAUC are coherent with the posterior over z but not computed from the same predictive
curves. That needs the summary map (2-h value, positive-part integral) inside the model and is left open. The
confirmatory analysis used `"independent"`; `"curve"` is reported as a sensitivity analysis (RESULTS.md).

**Proven and tested properties** (`tests/test_v0100.py`, `test_v0103.py`):
1. Σ_k ⪯ Σ_{k−1} in the Loewner order: no measurement increases the uncertainty (within the model).
   Since τ > 0, also measuring the fields reduces it even further: Σ(scalars + fields) ⪯ Σ(scalars).
2. The recursive Kalman-type update matches the batch formula and does not depend on the order.
3. Without context the base prediction is recovered exactly, and the predictor is not modified: **there is no
   retraining and there are no gradient steps when personalizing**.

### 2.3 How it is learned

J, J_f, R, σ_f and τ are fitted on the training episodes, without touching the predictor. The loss is the
**predictive likelihood** of each episode's queries given k random measurements from the same
episode (k between 1 and 5): exactly the task used later is trained (meta-learning; it is a
linear-Gaussian neural process on fixed features).

### 2.4 What to measure on a patient (`Twin.design_measurements`)

In the linear-Gaussian model the uncertainty after measuring does not depend on the measured value, so one can
choose what to measure before measuring:

- D-optimal: EIG(x) = ½ log det(I + Σ^{1/2} J_xᵀ R⁻¹ J_x Σ^{1/2}) (information about z);
- oriented to a target G (the conditions x* of interest, J_G = J(x*)):
  Δ_G(x) = tr[ J_G Σ J_xᵀ (J_x Σ J_xᵀ + R)⁻¹ J_x Σ J_Gᵀ ] (variance reduction of G),
  with acquisition Δ_G(x) / C(x)^λ if each measurement has cost C.

### 2.5 When are two measurements enough? Expected gain of the target prediction (v0.12.2)

Σ_k ⪯ Σ_{k−1} says the uncertainty about the *patient* falls with every measurement. What matters clinically is
how much the error of a *specific* prediction falls. Under the model of §2.1 one can say exactly how much.

*Proposition 4 (proven).* Assume the linear-Gaussian model with known parameters (μ, J, J_f, R, σ_f, τ = 1),
z ~ N(0, I), and a query noise ε* independent of the context. Let e* = y(x*) − μ(x*) be the base prediction's
scaled residual at the query and m_C, Σ_C the posterior after the context C. Then the expected reduction of the
squared error when the base prediction is replaced by the memory's mean is

    Δ(x*, C) = E‖e*‖² − E‖e* − J* m_C‖² = tr[ J* (I − Σ_C) J*ᵀ ].

*Proof.* E‖e*‖² = tr(J*J*ᵀ) + tr R. Since e* − J* m_C = J*(z − m_C) + ε*, with z − m_C independent of the
context data, of covariance Σ_C (Gaussian conditioning), and ε* independent of both,
E‖e* − J* m_C‖² = tr(J* Σ_C J*ᵀ) + tr R. Subtracting gives the result. Δ ≥ 0 because Σ_C ⪯ I. ∎

Consequences:
- **Falsifiable.** Two meals can teach a lot about the patient (small Σ_C in some directions) and still help
  little for the 2-h glucose of the next meal if they inform latent directions that J* ignores. Δ depends on the
  context only through Σ_C, so it is known *before* measuring (§2.4: Δ_G(x) is the same quantity for one
  added measurement, used to choose what to measure).
- **What it needs.** τ < 1 makes Σ_C a tempered, not exact, posterior; and with learned parameters Δ is the gain
  *the model expects*, which a misspecified model overstates. Whether the realized gain follows Δ is therefore
  an empirical question.
- **Test** (`experiments/exp_real_cgmacros.py`, exploratory). On held-out CGMacros participants, every pair of
  their first five meals is a k = 2 context and the meals from the sixth on are the queries. For each context,
  Δ (averaged over the queries) is compared with the realized reduction of squared error, pooled and within
  participant, and with the gain of the simplest per-patient correction (base + mean residual of the two
  meals), which learns no meal-dependent sensitivity. Results: RESULTS.md.

### 2.6 Limits

It is a linear-Gaussian model on learned features. Σ measures the uncertainty **within the model**: if
the patient is outside what the predictor knows, the posterior shrinks all the same and the reported
uncertainty is optimistic. Measured in v0.10.4: with a shift in the inputs, the memory's fields
degrade (advection-diffusion). §4-§6 exist for that reason.

---

## 3. Risk, failure and tolerance

A prediction **fails** if its error, divided by a per-output tolerance t_j and averaged, exceeds 1:

    fails(ŷ, y) = 1[ (1/D) Σ_j |ŷ_j − y_j| / t_j > 1 ]        (preregistered, `failure="mean"`).

**What exactly this certifies (v0.12.2).** The mean lets one output offset another: with two outputs, a 2-h
glucose error of 1.8 tolerances and an iAUC error of 0 average 0.9, and the prediction counts as a success. If
the clinical claim is "the 2-h glucose is within tolerance", the event to certify is |ŷ_2h − y_2h| > t_2h
(`failure=0`); if every output must be right, max_j |ŷ_j − y_j| / t_j > 1 (`failure="max"`). These are different
questions with possibly very different coverage; `BayesCertificate(failure=...)` and
`Twin.calibrate_bayes(failure=...)` certify any of them (the support signal is aggregated over the outputs in the
same way). A missing or non-finite prediction or truth always counts as a failure (v0.12.2).

Single criterion for the tolerances (v0.10.4 proposal, `configs/preregistration.yaml`):

    t_j = max( 0.25 × SD_j ,  measurement floor_j ),

with SD_j the population standard deviation of output j. It is a property of the simulator, not of the model,
so fixing it does not look at any result. An error of a quarter of the spread leaves less than
~6 % of the variance unexplained: the prediction distinguishes patients. The floor avoids demanding less error than that of the
measurement it will be compared with (in blood: viscometer precision, CV ≈ 1-7.5 %).

---

## 4. Abstention with a guarantee: Learn-then-Test (`colony.py`, `bayes_system.py`)

**What is guaranteed** (*Theorem*, Angelopoulos et al. 2021, stated with its protocol, v0.12.2).

- *Population and sampling.* Calibration patients and the new patient are drawn i.i.d. from the same population.
- *Independence from fitting.* The predictor, the memory, the reference set (which fixes the threshold grid) and,
  with the composite rule, the sentinel's calibration set are all fitted on patients disjoint from the
  calibration patients, and are frozen before calibrating (enforced: `Twin._assert_not_memory_data`,
  `assert_disjoint`, the SHA-256 fingerprint).
- *Protocol.* For each patient: k context measurements chosen by a rule fixed in advance (in the simulators: k
  random measurements of the patient), the observation model of the context (which modality was measured:
  scalars, fields, both; `fields_used`, `observation`), and ONE query chosen by a rule fixed in advance.
- *Event.* "fails" as defined in §3, with the `failure` rule fixed in advance.

Then, with probability ≥ 1 − δ over the calibration set,

    P( fails | accepted ) ≤ α           (selective risk; α = preregistered risk)

for a new patient under the same protocol. A prediction made under another protocol (missing fields, other
observation model, non-finite context) is outside the guarantee and `predict_bayes` does not accept it
(`certificate_protocol_met = False`). The sentinel (§5) has a different, *marginal* guarantee under
exchangeability. In real data the natural protocol is temporal: the context is the patient's earlier meals and
the query a later one; a random choice of context can use a later meal to predict an earlier one (it did in the
v0.12.1 CGMacros evaluation, fixed in v0.12.2). No certificate is computed on CGMacros (45 participants).

**How** (Angelopoulos, Bates et al., 2021). A confidence signal a(x*) (higher = more reliable) and a
grid of thresholds λ_1 > λ_2 > … **fixed with data not used for calibration** (the validation set). For
each λ one tests H_0: risk(λ) > α with the exact binomial p-value p(λ) = P(Bin(m, α) ≤ failures), m =
accepted. The thresholds are scanned from the strictest to the most permissive, stopping at the first one with p > δ
(**fixed-sequence testing**: it controls the family-wise error without correction because the order was fixed before
seeing the data). The certified threshold is the last accepted one; if none is, it abstains on everything.

Consequences worth keeping in mind:
- **Minimum size.** With zero failures, m ≥ ⌈log δ / log(1 − α)⌉ accepted are needed to certify
  (22 with α = δ = 0.1). If many predictions fail, hundreds of calibration patients are needed.
- **Several protocols.** With one certificate per number of measurements k, δ is split among them (union
  bound) so that all hold at once.
- **The guarantee is only for the calibration population.** Out of distribution it promises nothing.
- **The certificate is bound** to the SHA-256 fingerprint of the agents and the memory: if either changes,
  it refuses to accept.

**Confidence signals for the memory** (`SIGNALS`):

| Signal | a(x*) = −(1/D) Σ_j s_j(x*) / t_j, with s_j² = |
|---|---|
| `bayes` | [J* Σ_k J*ᵀ + R]_jj (posterior uncertainty) |
| `bayes+ensemble` | the above + Var_a[μ_a(x*)]_j (disagreement between agents) |
| `bayes+context` | the `bayes` term × max(1, z_C) (Birge ratio, §6.2) |
| `bayes+ensemble+context` | both |

---

## 5. Sentinel: does this patient resemble the known ones? (`sentinel.py`, `bayes_system.py`)

A **per-patient conformal p-value**. With a surprise score S (higher = more unusual), fixed before
calibrating, and n known calibration patients:

    p = ( #{ i : S_i ≥ S } + 1 ) / ( n + 1 ),       alarm if p ≤ α_c.

**Guarantee (proven):** if the new patient is exchangeable with the calibration patients,
P(alarm) ≤ α_c. It is **marginal**: averaged over calibration sets. For a fixed set, the
false-alarm rate conditional on that set is random: with i.i.d. continuous scores, ℓ = ⌊α_c(n + 1)⌋ and
1 ≤ ℓ ≤ n, it follows **Beta(ℓ, n + 1 − ℓ)** over calibration sets, of mean ℓ/(n + 1) ≤ α_c (v0.12.2: the
parameters were written swapped before, which would give a mean near 1 − α_c). With
n = 120 and α_c = 0.1 (ℓ = 12, Beta(12, 109), SD 0.027) it can fall between ~0.05 and ~0.16 (checked in v0.10.4 with 300 random splits:
mean 0.099-0.103). That is why calibration uses 300 patients.

Three scores are implemented:
- **v0.8 (ACh/NE):** leave-one-measurement-out ensemble error, normalized by the spread across
  agents plus a floor (`Sentinel`).
- **Bayesian (`BayesSentinel`):** with k context measurements, z = mean over the patient's remaining
  measurements of (1/D) Σ_j (y_j − ŷ_j)² / Var_j, with the posterior predictive.
- **Context (`ContextSentinel`):** uses **only the k measurements available at prediction time**. Each
  one is predicted with the posterior of the other k − 1 (leave-one-out, independent of the order):

      z_C = (1/k) Σ_i ½ [ (1/D) Σ_j r_ij² / v_ij  +  (1/(N F)) Σ_n r^f_in² / v^f_in ],

  with r the residuals and v the predictive variances (scalars and fields). With k = 1 the measurement is
  compared with the predictive without context.

---

## 6. Composite rule and context signal (v0.10.4)

### 6.1 Composite rule: context sentinel + certificate

A prediction is accepted only if **the context sentinel does not raise an alarm and** the support exceeds the threshold:

    accept(x*) = 1[ p_C > α_c ]  ·  1[ a(x*) ≥ λ ].

**Why the guarantee still holds.** The sentinel is calibrated with a third group of patients,
disjoint from the reference and from the certificate's calibration, and is then frozen. Then
ã(x*) = a(x*) if there is no alarm and ã(x*) = −10⁹ if there is one is a fixed function of each patient, and LTT
on ã is valid exactly as it is on a. So that the gate is not lost, the grid is restricted to
λ ≥ −5·10⁸ (a fixed transformation of the grid, decided before seeing the calibration): no threshold
admits a patient with an alarm.

### 6.2 Context signal: Birge ratio

If the model describes the patient well, each term of z_C has expectation ≈ 1 (a residual divided by
its predictive variance). If z_C > 1, the memory is **optimistic for this patient** and its
uncertainty should be inflated:

    s_j(x*)² ← s_j(x*)² · max(1, z_C).

This is the classical correction of a fit whose χ² per degree of freedom exceeds 1 (Birge ratio). It has no
parameters to estimate, so it does not affect the validity of LTT. `predict_bayes` returns the already
inflated SD.

**What the data say (v0.10.4 pilot, 3 seeds):** z_C detects out-of-distribution patients very well
(in blood, the 60/20/20 mixture goes from risk 0.07 to 0.02 while keeping 0.91 coverage of the
known patients), but it does not rank the in-distribution errors in Burgers or in advection-diffusion (AUROC ≈
0.67-0.74). There the failures come from the base predictor's error at certain conditions, not from the patient.

---

## 7. The other components (general framework)

- **Colony** (`colony.py`): collective decision of A agents by value-proportional recruitment,
  cross inhibition and quorum (Seeley et al., Science 2012). *Data:* it improves neither prediction nor
  abstention compared with the mean and spread of the ensemble.
- **Foraging stopping rule** (`foraging.py`): marginal value theorem (Charnov 1976): keep
  simulating while the marginal gain g'(n) exceeds the mean rate g(n)/(n + τ), with a giving-up time.
  *Data:* it saves between a third and a half of the simulations when the pool of new cases
  runs out (1-2 seeds per domain); the version with measured gain did not stop after its reference was fixed.
- **Plasmodial memory** (`memory/plasmodial.py`): *Physarum*-type conductance network; novelty is the
  Kirchhoff effective resistance from the query to ground. *Data:* it does not beat a nearest neighbor.
- **Microvascular network** (`network.py`): exact Kirchhoff and Pries phase separation; conserves plasma
  and cells to machine precision.

---

## 8. What is proven, what is measured and what is unknown

| Claim | Status |
|---|---|
| Σ_k ⪯ Σ_{k−1}; Kalman = batch; no context = base | Proven and tested |
| Expected gain Δ(x*, C) = tr[J*(I − Σ_C)J*ᵀ] (model with known parameters) | Proven and tested (Monte Carlo); on real data: measured, exploratory |
| `observation="curve"`: a curve's own summaries add no information | By construction; tested |
| Non-increasing Hopfield energy: continuous time and `armijo` steps; Lotka-Volterra Lyapunov function; dissipation ≥ 0 | Proven and tested |
| Non-increasing Hopfield energy with a fixed step | Not guaranteed; measured only |
| Selective risk ≤ α with prob. ≥ 1 − δ (LTT), also with the composite rule | Proven (under exchangeability); tested in `tests/` |
| Sentinel false alarms ≤ α_c (marginal) | Proven; measured (0.09-0.13 with α_c = 0.1) |
| The memory with fields is the best prediction with 2-5 measurements on known patients | Measured, synthetic, 10 seeds |
| The composite rule protects out of distribution | Measured, synthetic, 3-seed pilot (blood) |
| Certifiable abstention in PDE domains with the proposed tolerance | No: no signal suffices with the EHO as base |
| All of the above with real data | No evidence |

## References

- Angelopoulos, Bates, Candès, Jordan, Lei (2021). Learn then Test: calibrating predictive algorithms to
  achieve risk control. arXiv:2110.01052.
- Vovk, Gammerman, Shafer (2005). Algorithmic Learning in a Random World (conformal prediction).
- Ramsauer et al. (2021). Hopfield Networks is All You Need. ICLR. Hoover et al. (2023). Energy Transformer.
- Wu et al. (2024). Transolver. ICML. Li et al. (2021). Fourier Neural Operator. ICLR. Lu et al. (2021). DeepONet.
- Garnelo et al. (2018). Neural Processes (memory as inference over a per-task latent).
- Birge (1932). The calculation of errors by the method of least squares. Phys. Rev. 40:207.
- Charnov (1976). Optimal foraging, the marginal value theorem. Theor. Popul. Biol. 9:129.
- Seeley et al. (2012). Stop signals provide cross inhibition in collective decision-making by honeybee swarms. Science.
- Pries, Neuhaus, Gaehtgens (1992). Blood viscosity in tube flow: dependence on diameter and hematocrit. Am. J. Physiol.
- Tero et al. (2010). Rules for biologically inspired adaptive network design. Science. Kramar and Alim (2021). PNAS.
