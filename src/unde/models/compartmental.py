"""Family A, compartmental contagion, on engine E1: SI, SIS, SIR, SIRS, SEIR, SEIRS.

Network convention shared by all models: a susceptible node ``i`` is infected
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
from ..engines import e4_ode as E4


def _nonneg(name: str, v: float) -> float:
    v = float(v)
    if not (np.isfinite(v) and v >= 0):
        raise ValueError(f"{name} must be a finite non-negative number, got {v}")
    return v


class _MarkovEpidemic(Model):
    """Shared plumbing: build an E1 TransitionRule and dispatch to a scheme."""

    compartments: ClassVar[tuple[str, ...]]
    #: The scheme ``simulate`` uses when no ``method`` is given (the model's standard form).
    default_method: ClassVar[str] = "gillespie"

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

    def simulate(self, state0, *, rng: RngLike, method: str | None = None,
                 t_max: float = np.inf, t_eval=None, max_events: int = 10_000_000,
                 dt: float | None = None, n_steps: int | None = None,
                 record_states: bool = False) -> Result:
        """Run the model. ``method`` defaults to the class's ``default_method``.

        ``method="gillespie"``: exact continuous-time stochastic simulation
        until ``t_max``, absorption or ``max_events``; ``t_eval`` gives state
        snapshots.

        ``method="synchronous"`` / ``"asynchronous"``: the exponential
        discretisation with step ``dt`` for ``n_steps`` steps.

        ``method="sequential"``: random-sequential Monte Carlo, ``n_steps``
        sweeps in which every node in turn (fresh random order each sweep)
        takes each transition with probability equal to its rate (rates must
        sum to at most 1). Time is counted in sweeps.
        """
        rule = self.rule()
        method = self.default_method if method is None else method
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
        elif method == "sequential":
            if n_steps is None:
                raise ValueError("the sequential method needs n_steps")
            run = E1.asynchronous(self.substrate, rule.sequential(), state0, rng=rng,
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


def _mean_field(rhs, y0, t) -> np.ndarray:
    """Homogeneous mean-field ODE solved on E4 at times ``t`` (prepends 0 if needed)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    grid = t if t[0] == 0 else np.concatenate([[0.0], t])
    if grid.size == 1:
        return np.asarray(y0, dtype=float)[None, :]
    run = E4.integrate(rhs, y0, grid, rtol=1e-11, atol=1e-13)
    return run.x if t[0] == 0 else run.x[1:]


@implements("PM-001", engine="E1")
class SI(_MarkovEpidemic):
    """SI (susceptible-infected) on a network: infection is permanent.

    Standard form (Pastor-Satorras et al., Rev. Mod. Phys. 87, 925 (2015),
    https://doi.org/10.1103/revmodphys.87.925): states S=0, I=1;
    ``S -> I`` at rate ``beta * sum_j A[j, i] [x_j = I]``. No recovery.

    Because transmission delays are memoryless, node ``i``'s infection time
    equals its distance from the seeds when each arc ``j -> i`` gets an
    independent ``Exp(beta A[j, i])`` length (first-passage percolation).

    Analytic results:

    * ``"mean_field"`` - homogeneous mean field ``di/dt = beta k i (1 - i)``,
      logistic ``i(t) = i0 e^{beta k t} / (1 - i0 + i0 e^{beta k t})``.
    * ``"complete_graph_takeover_time"`` - exact expected time until all
      ``N`` nodes are infected on the unweighted complete graph, from ``m0``
      infected: ``sum_{m=m0}^{N-1} 1 / (beta m (N - m))``.

    The workbook's mechanism text also mentions push and pull gossip; those
    discrete-round protocols are not part of this continuous-time model.
    """

    compartments = ("S", "I")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, beta: float):
        super().__init__(substrate)
        self._check_weights()
        self.beta = _nonneg("beta", beta)
        self.params = {"beta": self.beta}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(2, (E1.Induced(0, 1, 1, self.beta),))

    def analytic(self, quantity: str, *, t=None, i0: float | None = None, k: float | None = None,
                 m0: int = 1):
        if quantity == "mean_field":
            if t is None or i0 is None:
                raise ValueError("mean_field needs t and i0")
            a = self.beta * self._mean_degree(k)
            e = np.exp(a * np.asarray(t, dtype=float))
            return i0 * e / (1 - i0 + i0 * e)
        if quantity == "complete_graph_takeover_time":
            N = self.n
            if not (1 <= m0 <= N) or self.beta == 0:
                raise ValueError("need 1 <= m0 <= N and beta > 0")
            m = np.arange(m0, N)
            return float(np.sum(1.0 / (self.beta * m * (N - m))))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


@implements("PM-004", engine="E1")
class SIRS(_MarkovEpidemic):
    """SIRS: SIR with waning immunity.

    Standard form (Pastor-Satorras et al. 2015, https://doi.org/10.1103/revmodphys.87.925):
    states S=0, I=1, R=2; ``S -> I`` at rate ``beta * sum_j A[j, i] [x_j = I]``;
    ``I -> R`` at rate ``gamma``; ``R -> S`` at rate ``omega`` (loss of immunity).
    ``omega = 0`` is SIR; ``omega -> inf`` is SIS with recovery rate ``gamma``.

    Analytic (homogeneous mixing, ``k`` = mean weighted in-degree by default):

    * ``"endemic_state"`` - ``(s*, i*, r*)`` with ``s* = gamma / (beta k)``,
      ``i* = omega (1 - s*) / (gamma + omega)`` when ``beta k > gamma``, else
      the disease-free state ``(1, 0, 0)``.
    * ``"mean_field"`` - ``(s, i, r)`` at times ``t`` from the mean-field ODE
      ``s' = -beta k s i + omega r``, ``i' = beta k s i - gamma i``,
      ``r' = gamma i - omega r`` (integrated on E4), from ``i0``.
    """

    compartments = ("S", "I", "R")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, beta: float, gamma: float, omega: float):
        super().__init__(substrate)
        self._check_weights()
        self.beta, self.gamma, self.omega = _nonneg("beta", beta), _nonneg("gamma", gamma), _nonneg("omega", omega)
        self.params = {"beta": self.beta, "gamma": self.gamma, "omega": self.omega}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(3, (E1.Induced(0, 1, 1, self.beta), E1.Spontaneous(1, 2, self.gamma),
                                     E1.Spontaneous(2, 0, self.omega)))

    def _can_absorb(self) -> bool:
        return self.omega == 0 and self.gamma > 0

    def analytic(self, quantity: str, *, t=None, i0: float | None = None, k: float | None = None):
        bk = self.beta * self._mean_degree(k)
        g, w = self.gamma, self.omega
        if quantity == "endemic_state":
            if bk <= g:
                return np.array([1.0, 0.0, 0.0])
            s = g / bk
            i = w * (1 - s) / (g + w) if (g + w) > 0 else 0.0
            return np.array([s, i, 1 - s - i])
        if quantity == "mean_field":
            if t is None or i0 is None:
                raise ValueError("mean_field needs t and i0")

            def rhs(_, y):
                s, i, r = y
                return np.array([-bk * s * i + w * r, bk * s * i - g * i, g * i - w * r])
            return _mean_field(rhs, np.array([1 - i0, i0, 0.0]), t)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


@implements("PM-005", engine="E1")
class SEIR(_MarkovEpidemic):
    """SEIR: SIR with a latent (exposed, not yet infectious) stage.

    Standard form (Pastor-Satorras et al. 2015, https://doi.org/10.1103/revmodphys.87.925):
    states S=0, E=1, I=2, R=3; ``S -> E`` at rate ``beta * sum_j A[j, i] [x_j = I]``;
    ``E -> I`` at rate ``sigma``; ``I -> R`` at rate ``gamma``.

    Analytic (homogeneous mixing):

    * ``"R0"`` - ``beta k / gamma`` (the latent stage does not change it).
    * ``"final_size"`` - the same Kermack-McKendrick final size as SIR
      (Lambert W), from an initial infected fraction ``i0``.
    * ``"growth_rate"`` - the early exponential growth rate ``r``, the
      positive root of ``(r + sigma)(r + gamma) = sigma beta k``.
    * ``"mean_field"`` - ``(s, e, i, r)`` at times ``t`` from the mean-field
      ODE (integrated on E4), from an initial infected fraction ``i0``.
    """

    compartments = ("S", "E", "I", "R")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, beta: float, sigma: float, gamma: float):
        super().__init__(substrate)
        self._check_weights()
        self.beta, self.sigma, self.gamma = _nonneg("beta", beta), _nonneg("sigma", sigma), _nonneg("gamma", gamma)
        self.params = {"beta": self.beta, "sigma": self.sigma, "gamma": self.gamma}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(4, (E1.Induced(0, 1, 2, self.beta), E1.Spontaneous(1, 2, self.sigma),
                                     E1.Spontaneous(2, 3, self.gamma)))

    def initial_state(self, *, infected=None, count: int | None = None,
                      fraction: float | None = None, rng: RngLike | None = None) -> np.ndarray:
        """All susceptible except the seeds, which start infectious (I)."""
        x = np.zeros(self.n, dtype=np.int64)
        x[seed_mask(self.n, seeds=infected, count=count, fraction=fraction, rng=rng)] = 2
        return x

    def _can_absorb(self) -> bool:
        return self.gamma > 0 and self.sigma > 0

    def analytic(self, quantity: str, *, t=None, i0: float | None = None, k: float | None = None):
        bk = self.beta * self._mean_degree(k)
        g, sg = self.gamma, self.sigma
        if quantity == "growth_rate":
            return float((-(sg + g) + np.sqrt((sg - g) ** 2 + 4 * sg * bk)) / 2)
        if quantity == "mean_field":
            if t is None or i0 is None:
                raise ValueError("mean_field needs t and i0")

            def rhs(_, y):
                s, e, i, r = y
                return np.array([-bk * s * i, bk * s * i - sg * e, sg * e - g * i, g * i])
            return _mean_field(rhs, np.array([1 - i0, 0.0, i0, 0.0]), t)
        if g == 0:
            raise ValueError("R0 and final size need gamma > 0")
        R0 = bk / g
        if quantity == "R0":
            return R0
        if quantity == "final_size":
            if i0 is None or not (0 <= i0 <= 1):
                raise ValueError("final_size needs i0 in [0, 1]")
            if R0 == 0:
                return i0
            s0 = 1.0 - i0
            return 1.0 - float(np.real(-lambertw(-R0 * s0 * np.exp(-R0), 0) / R0))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


@implements("PM-006", engine="E1")
class SEIRS(_MarkovEpidemic):
    """SEIRS: SEIR with waning immunity.

    Standard form (Pastor-Satorras et al. 2015, https://doi.org/10.1103/revmodphys.87.925):
    states S=0, E=1, I=2, R=3; ``S -> E`` at rate ``beta * sum_j A[j, i] [x_j = I]``;
    ``E -> I`` at rate ``sigma``; ``I -> R`` at rate ``gamma``; ``R -> S`` at
    rate ``omega``. ``omega = 0`` is SEIR (PM-005).

    Analytic (homogeneous mixing, ``k`` = mean weighted in-degree by default):

    * ``"R0"`` - ``beta k / gamma``.
    * ``"endemic_state"`` - ``(s*, e*, i*, r*)``: ``s* = gamma / (beta k)``
      and, since the four flows balance (``beta k s i = sigma e = gamma i = omega r``),
      ``i* = (1 - s*) / (1 + gamma/sigma + gamma/omega)``, ``e* = gamma i*/sigma``,
      ``r* = gamma i*/omega``; the disease-free ``(1, 0, 0, 0)`` when
      ``beta k <= gamma``. Needs ``sigma, omega > 0``.
    * ``"mean_field"`` - ``(s, e, i, r)`` at times ``t`` from the mean-field
      ODE (integrated on E4), from an initial infectious fraction ``i0``.
    """

    compartments = ("S", "E", "I", "R")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, beta: float, sigma: float, gamma: float, omega: float):
        super().__init__(substrate)
        self._check_weights()
        self.beta, self.sigma = _nonneg("beta", beta), _nonneg("sigma", sigma)
        self.gamma, self.omega = _nonneg("gamma", gamma), _nonneg("omega", omega)
        self.params = {"beta": self.beta, "sigma": self.sigma, "gamma": self.gamma, "omega": self.omega}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(4, (E1.Induced(0, 1, 2, self.beta), E1.Spontaneous(1, 2, self.sigma),
                                     E1.Spontaneous(2, 3, self.gamma), E1.Spontaneous(3, 0, self.omega)))

    initial_state = SEIR.initial_state

    def _can_absorb(self) -> bool:
        return self.omega == 0 and self.gamma > 0 and self.sigma > 0

    def analytic(self, quantity: str, *, t=None, i0: float | None = None, k: float | None = None):
        bk = self.beta * self._mean_degree(k)
        sg, g, w = self.sigma, self.gamma, self.omega
        if quantity == "R0":
            if g == 0:
                raise ValueError("R0 needs gamma > 0")
            return bk / g
        if quantity == "endemic_state":
            if sg == 0 or w == 0:
                raise ValueError("the endemic state needs sigma > 0 and omega > 0")
            if bk <= g:
                return np.array([1.0, 0.0, 0.0, 0.0])
            s = g / bk
            i = (1 - s) / (1 + g / sg + g / w)
            return np.array([s, g * i / sg, i, g * i / w])
        if quantity == "mean_field":
            if t is None or i0 is None:
                raise ValueError("mean_field needs t and i0")

            def rhs(_, y):
                s, e, i, r = y
                return np.array([-bk * s * i + w * r, bk * s * i - sg * e, sg * e - g * i, g * i - w * r])
            return _mean_field(rhs, np.array([1 - i0, 0.0, i0, 0.0]), t)
        raise ValueError(f"unknown analytic quantity {quantity!r}")
