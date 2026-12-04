# The paper: story, objective and structure (agreed on 4 December 2026)

## One sentence
Surrogate models of physiology predict the average patient; the clinic needs a prediction for *this* patient,
made from very few of their own measurements, that knows when it must not be used.

## Objective
To turn any trained surrogate model into a patient-specific prediction that knows when it can be trusted:
adapt it to a patient with a few measurements, certify which predictions can be used, and detect the
patients for whom the model does not apply.

## The thread: three questions, one layer
1. **How do I adapt the model to a patient with two measurements?** A low-rank Bayesian memory on top of the
   trained predictor, y = μ(x) + J(x) z + ε: the patient's posterior over z is closed-form, needs no
   retraining and comes with its uncertainty. (H1)
2. **When can I use that prediction?** A Learn-then-Test certificate on that uncertainty: among the accepted
   predictions, the fraction that misses the clinical tolerance stays below the requested risk with
   probability 1 - δ. (H2)
3. **And if the patient is unlike any the model has seen?** The certificate only holds in distribution. A
   conformal sentinel checks whether the patient's own measurements are consistent with each other under the
   model; the composite rule accepts only if both tests pass. (H3)

The base predictor is interchangeable (EHO, FNO, Transolver, MLP): the contribution is the layer.

## Evidence
| Case | Role | Data | Hypotheses |
|---|---|---|---|
| **Glucose response to meals in T2D** (main clinical case) | what a CGM records: the 2-h postprandial glucose and the 0-2 h iAUC after each meal | Dalla Man 2007 meal model (simulator, confirmatory); CGMacros, 45 real participants (exploratory) | H1-H3 on the simulator; H1 and the sentinel on real patients |
| Hemorheology in T2D | a second physiological simulator | blood domain | H1-H3 |
| Burgers and advection-diffusion | generality across PDEs, and a limit | PDE simulators | H1-H3; limit: nothing can be certified when the base predictor fails much more often than the requested risk |

Why glucose leads: the outputs are clinical routine (the 2-h postprandial glucose is a diagnostic and
treatment target; CGM gives the curve), the protocol is natural (a patient's first meals are the context), and
real data exist. Viscosity is rarely measured in the clinic, so hemorheology moves to second place.

## Draft abstract
Surrogate models of physiology predict the average patient well, but clinical use needs predictions for one
patient, from few of their own measurements, together with a way of knowing when not to use them. We propose a
layer that is added to any trained predictor and turns it into a patient-specific model with certified
abstention. A low-rank Bayesian memory adapts the prediction to a patient from k = 2 of their measurements, in
closed form and with its uncertainty; a Learn-then-Test certificate guarantees that the risk of the accepted
predictions does not exceed a chosen level; and a conformal sentinel detects, from the same measurements, the
patients who lie outside the training population. On the glucose response to meals in type 2 diabetes (a
physiological simulator and real continuous-glucose-monitoring data), on blood rheology and on two PDEs, with
preregistered hypotheses and tolerances, we show [confirmatory results]. The layer also tells when a base
predictor is too inaccurate for any certificate.

Tentative title: *Personalizing a surrogate model from two measurements, and knowing when not to trust it.*

## Structure
1. Introduction: the average-patient problem; three gaps (adaptation with few measurements, guarantees on
   what is accepted, patients outside the population); contributions.
2. Method: memory (closed-form posterior), certificate (LTT on the posterior uncertainty), sentinel and
   composite rule. Math in `docs/THEORY.md`.
3. Experimental design: preregistration (`configs/preregistration.yaml`, addendum for glucose), tolerances
   0.25 x population SD with a measurement floor, test population 60/20/20, confirmatory seeds 1000-1009.
4. Results: H1, H2, H3 on glucose; the same on blood and the PDEs; real patients (exploratory).
5. Limits: certification needs a base predictor whose failure rate is not far above the requested risk;
   45 real participants are too few to calibrate a certificate; the meal "speed" of real meals is approximated
   from their composition.
6. Discussion.

Out of the main story: the Hopfield core, the ecology and the colony (v0.1-v0.9). The EHO appears only as one
base predictor and the colony as a baseline (appendix).
