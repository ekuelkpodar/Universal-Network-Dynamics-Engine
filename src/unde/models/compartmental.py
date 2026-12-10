"""Family A, compartmental contagion, on engine E1.

Network convention shared by both models: a susceptible node ``i`` is infected
by each infected in-neighbour ``j`` at rate ``beta * A[j, i]`` (so on an
unweighted graph, ``beta`` per infected neighbour). This is the standard
continuous-time Markovian ("individual-based") network epidemic of
Pastor-Satorras et al., Rev. Mod. Phys. 87, 925 (2015).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from scipy.special import lambertw

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..core.rng import RngLike
from ..core.state import seed_mask
from ..engines import e1_discrete as E1
from ..engines import e3_linear as E3


def _nonneg(name: str, v: float) -> float:
    v = float(v)
    if not (np.isfinite(v) and v >= 0):
        raise ValueError(f"{name} must be a finite non-negative number, got {v}")
    return v


class _MarkovEpidemic(Model):
    """Shared plumbing: build an E1 TransitionRule and dispatch to a scheme."""

    compartments: ClassVar[tuple[str, ...]]

    def rule(self) -> E1.TransitionRule:
        raise NotImplementedError

    def _check_weights(self):
        if self.substrate.has_negative_weights():
            raise ValueError("epidemic models need non-negative edge weights")

    def initial_state(self, *, infected=None, count: int | None = None,
                      fraction: float | None = None, rng: RngLike | None = None) -> np.ndarray:
        """All nodes susceptible except the infected seeds (indices/mask, a
        random ``count`` or a random ``fraction``)."""
        x = np.zeros(self.n, dtype=np.int64)
        x[seed_mask(self.n, seeds=infected, count=count, fraction=fraction, rng=rng)] = 1
        return x

    def simulate(self, state0, *, rng: RngLike, method: str = "gillespie",
                 t_max: float = np.inf, t_eval=None, max_events: int = 10_000_000,
                 dt: float | None = None, n_steps: int | None = None,
                 record_states: bool = False) -> Result:
        """Run the epidemic.

        ``method="gillespie"`` (default; the model's standard continuous-time
        form): exact stochastic simulation until ``t_max``, absorption or
        ``max_events``; ``t_eval`` gives state snapshots.

        ``method="synchronous"`` / ``"asynchronous"``: the exponential
        discretisation with step ``dt`` for ``n_steps`` steps.
        """
        rule = self.rule()
        if method == "gillespie":
            if not (np.isfinite(t_max) or max_events < 10_000_000) and not self._can_absorb():
                raise ValueError(f"{type(self).__name__} may never absorb; give t_max or max_events")
            run = E1.gillespie(self.substrate, rule, state0, rng=rng, t_max=t_max,
                               max_events=max_events, t_eval=t_eval)
            times_states = t_eval
        elif method in ("synchronous", "asynchronous"):
            if dt is None or n_steps is None:
                raise ValueError("stepped methods need dt and n_steps")
            scheme = E1.synchronous if method == "synchronous" else E1.asynchronous
            run = scheme(self.substrate, rule.discretize(dt), state0, rng=rng,
                         n_steps=n_steps, record_states=record_states)
            times_states = run.times if record_states else None
        else:
            raise ValueError(f"unknown method {method!r}")
        traj = {name: run.counts[:, k] for k, name in enumerate(self.compartments)}
        return Result(
            final_state=run.final_state, times=run.times, trajectory=traj, states=run.states,
            meta={"method": method, "n_events": run.n_events, "stop_reason": run.stop_reason,
                  "state_times": None if times_states is None else np.asarray(times_states),
                  "params": self.params},
        )

    def _can_absorb(self) -> bool:
        return True

    def _mean_degree(self, k: float | None) -> float:
        return float(np.mean(self.substrate.in_degree(weighted=True))) if k is None else float(k)


@implements("PM-002", engine="E1")
class SIS(_MarkovEpidemic):
    """SIS (susceptible-infected-susceptible) on a network.

    Standard form (Pastor-Satorras, Castellano, Van Mieghem & Vespignani,
    "Epidemic processes in complex networks", Rev. Mod. Phys. 87, 925 (2015),
    https://doi.org/10.1103/revmodphys.87.925): states S=0, I=1;
    ``S -> I`` at rate ``beta * sum_j A[j, i] [x_j = I]``; ``I -> S`` at rate ``mu``.

    Parameters: ``beta`` (per-contact transmission rate), ``mu`` (recovery rate).

    Analytic results (``analytic(quantity, ...)``):

    * ``"epidemic_threshold"`` - N-intertwined mean-field threshold
      ``tau_c = 1 / rho(A)`` for the effective rate ``beta / mu``
      (Van Mieghem, Omic & Kooij 2009, https://doi.org/10.1109/tnet.2008.925623).
    * ``"endemic_prevalence"`` - homogeneous mean-field ``max(0, 1 - mu / (beta k))``.
    * ``"mean_field"`` - homogeneous mean-field prevalence ``i(t)`` solving
      ``di/dt = beta k i (1 - i) - mu i`` (closed-form logistic), for ``t`` and ``i0``.

    ``k`` defaults to the mean weighted in-degree; homogeneous mean field is
    exact for the complete graph as ``N -> inf`` with ``beta k`` fixed.
    """

    compartments = ("S", "I")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, beta: float, mu: float):
        super().__init__(substrate)
        self._check_weights()
        self.beta, self.mu = _nonneg("beta", beta), _nonneg("mu", mu)
        self.params = {"beta": self.beta, "mu": self.mu}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(2, (E1.Induced(0, 1, 1, self.beta), E1.Spontaneous(1, 0, self.mu)))

    def _can_absorb(self) -> bool:
        return False  # the all-S state is absorbing but may take exponentially long

    def analytic(self, quantity: str, *, t=None, i0: float | None = None, k: float | None = None):
        if quantity == "epidemic_threshold":
            return 1.0 / E3.spectral_radius(self.substrate.adjacency())
        k = self._mean_degree(k)
        if quantity == "endemic_prevalence":
            return max(0.0, 1.0 - self.mu / (self.beta * k)) if self.beta * k > 0 else 0.0
        if quantity == "mean_field":
            if t is None or i0 is None:
                raise ValueError("mean_field needs t and i0")
            t = np.asarray(t, dtype=float)
            a, b = self.beta * k - self.mu, self.beta * k
            if a == 0:
                return i0 / (1 + b * i0 * t)
            e = np.exp(-a * t)
            return a * i0 / (b * i0 * (1 - e) + a * e)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


@implements("PM-003", engine="E1")
class SIR(_MarkovEpidemic):
    """SIR (susceptible-infected-removed) on a network.

    Standard form: the Kermack-McKendrick model (Proc. R. Soc. A 115, 700
    (1927), https://doi.org/10.1098/rspa.1927.0118) in its constant-rate special
    case, placed on a network as a continuous-time Markov process: states
    S=0, I=1, R=2; ``S -> I`` at rate ``beta * sum_j A[j, i] [x_j = I]``;
    ``I -> R`` at rate ``gamma``.

    Parameters: ``beta`` (per-contact transmission rate), ``gamma`` (removal rate).

    Analytic results (homogeneous mixing, ``k`` = mean weighted in-degree by default):

    * ``"R0"`` - ``beta k / gamma``.
    * ``"final_size"`` - the final removed fraction ``r_inf`` from the
      Kermack-McKendrick final-size equation ``s_inf = s0 exp(-R0 (1 - s_inf))``
      with ``s0 = 1 - i0``, solved exactly as
      ``s_inf = -W0(-R0 s0 exp(-R0)) / R0`` (principal Lambert-W branch).
    """

    compartments = ("S", "I", "R")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, beta: float, gamma: float):
        super().__init__(substrate)
        self._check_weights()
        self.beta, self.gamma = _nonneg("beta", beta), _nonneg("gamma", gamma)
        self.params = {"beta": self.beta, "gamma": self.gamma}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(3, (E1.Induced(0, 1, 1, self.beta), E1.Spontaneous(1, 2, self.gamma)))

    def _can_absorb(self) -> bool:
        return self.gamma > 0

    def analytic(self, quantity: str, *, i0: float | None = None, k: float | None = None):
        k = self._mean_degree(k)
        if self.gamma == 0:
            raise ValueError("analytic SIR results need gamma > 0")
        R0 = self.beta * k / self.gamma
        if quantity == "R0":
            return R0
        if quantity == "final_size":
            if i0 is None or not (0 <= i0 <= 1):
                raise ValueError("final_size needs i0 in [0, 1]")
            s0 = 1.0 - i0
            if R0 == 0:
                return i0
            s_inf = float(np.real(-lambertw(-R0 * s0 * np.exp(-R0), 0) / R0))
            return 1.0 - s_inf
        raise ValueError(f"unknown analytic quantity {quantity!r}")
