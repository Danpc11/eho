"""Foraging stopping rule (v0.8): when to stop simulating.

Problem (v0.7, Burgers): the colony stopped after 3 simulations (error 0.997) when the greedy rule,
with 16, reached 0.599. It used the QUORUM for two different things: choosing a candidate and deciding to stop.
Temnothorax ants use the quorum to commit to an already evaluated site (Pratt and Sumpter,
PNAS 2006); foraging animals decide when to leave a patch with a different rule.

Marginal value theorem (Charnov, Theor. Popul. Biol. 1976): with accumulated gain g(n) after n
simulations and a fixed cost τ of a campaign (in simulation units), the mean rate is
    R*(n) = g(n) / (n + τ)
and it pays to continue while the marginal gain exceeds that rate: g'(n) ≥ R*(n). At the optimum n*,
g'(n*) = R*(n*), and the rule maximizes the gain per unit of compute (a provable property).

Here the gain of a simulation is what was learned from it, measured BEFORE retraining with the
site inspection: v = max(s - 1, 0), where s is the case's error normalized by the typical error
on what is known (s ≈ 1 = it was already predicted like the known cases: simulating it taught nothing).
g'(n) is estimated with an exponential moving average of v.

v0.9 reformulation. With v = max(s - 1, 0), half of the KNOWN cases counted as gain (the
median of s on the known cases is 1), and in one of two seeds the rule did not stop even though no new
cases were arriving. Now v = max(s / s_ref - 1, 0), with s_ref = 90th percentile of the normalized error on
the known cases (calibrated during training): only a case predicted worse than 90 % of the known ones teaches something.

Giving-up time (McNamara, Am. Nat. 1982): besides g' < R*, it is required that `giving_up` rounds have
passed without any simulation with v > useful_threshold. And it never stops before `n_min`
simulations (cold start: without evidence, stopping is not justified).
"""
from dataclasses import dataclass, field
from ._compat import SpanishAliases


@dataclass
class StoppingRule(SpanishAliases):
    tau: float = 8.0            # campaign cost in simulations (higher = more patient)
    beta: float = 0.5           # memory of the moving average of the marginal gain
    giving_up: int = 2          # rounds without useful simulations before giving up
    useful_threshold: float = 0.1    # minimum v for a simulation to count as useful
    reference: float = 1.0     # v0.9: normalized error above which a case teaches something
    n_min: int = 4              # minimum simulations before stopping is allowed
    gains: list = field(default_factory=list)
    marginal: float | None = None
    rounds_without_useful: int = 0
    stopping: bool = False

    @property
    def n(self):
        return len(self.gains)

    @property
    def mean_rate(self):
        return sum(self.gains) / (self.n + self.tau)

    def __post_init__(self):
        if not (self.reference > 0 and self.tau > 0 and 0.0 <= self.beta < 1.0):
            raise ValueError("StoppingRule: requires reference > 0, tau > 0 and 0 <= beta < 1")

    def register(self, s_per_simulation):
        """s_per_simulation: normalized error (before learning) of each simulation of the round.

        v0.9.3: the moving average is updated ONCE per round with the mean gain of the batch. The
        simulations of a round are run at the same time, so their order must not change the decision
        (before, [1,1,0,0] and [0,0,1,1] left marginals of 0.25 and 0.75)."""
        vs = []
        for s in s_per_simulation:
            s = float(s)
            if s != s or s in (float("inf"), float("-inf")):
                raise ValueError("StoppingRule: non-finite gain")
            vs.append(max(s / self.reference - 1.0, 0.0))
        if not vs:
            return self
        self.gains.extend(vs)
        mean = sum(vs) / len(vs)
        self.marginal = mean if self.marginal is None else self.beta * self.marginal + (1 - self.beta) * mean
        useful = any(v > self.useful_threshold for v in vs)
        self.rounds_without_useful = 0 if useful else self.rounds_without_useful + 1
        return self

    def register_measured(self, gain: float, n_simulations: int, risk_before: float | None = None,
                         relative_threshold: float = 0.02):
        """MEASURED gain of a round (v0.10): g = R(before) - R(after), with the risk evaluated on a
        reference that was not used for learning. It replaces the surprise (error before learning), which does
        not distinguish an informative simulation from a noisy or redundant one. g can be negative (forgetting).
        The rule is the same: continue while the marginal gain per simulation exceeds the accumulated mean
        rate (R_0 - R_t) / (n + τ), or until `giving_up` consecutive rounds without gain have passed.
        A round counts as useful if g exceeds relative_threshold × R(before)."""
        g, n = float(gain), int(n_simulations)
        if g != g or g in (float("inf"), float("-inf")) or n <= 0:
            raise ValueError("StoppingRule: invalid gain or number of simulations")
        v = g / n
        self.gains.extend([v] * n)
        self.marginal = v if self.marginal is None else self.beta * self.marginal + (1 - self.beta) * v
        floor = relative_threshold * abs(risk_before) if risk_before is not None else 0.0
        self.rounds_without_useful = 0 if g > floor else self.rounds_without_useful + 1
        return self

    def resume(self) -> bool:
        if self.stopping:
            return False
        if self.n < self.n_min or self.marginal is None:
            return True
        if self.rounds_without_useful < self.giving_up:
            return True
        # STRICT inequality (v0.9.3): with all gains at zero, marginal = rate = 0 and the
        # condition ">=" was always true: the rule never stopped
        if self.marginal > self.mean_rate + 1e-8:
            return True
        self.stopping = True
        return False

    def state(self):
        return {"simulations": self.n, "marginal": self.marginal, "mean_rate": self.mean_rate,
                "rounds_without_useful": self.rounds_without_useful, "stopping": self.stopping}
