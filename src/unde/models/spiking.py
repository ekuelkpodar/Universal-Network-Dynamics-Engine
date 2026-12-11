"""Pulse-coupled spiking models on the event-queue half of engine E5:
pulse-coupled oscillators (PM-062) and leaky integrate-and-fire networks (PM-071).

Both are simulated exactly (no time step): each unit's state is advanced in
closed form between events, and threshold crossings are scheduled from the
closed-form time to threshold. A spike of ``i`` reaches ``j`` along arc
``i -> j`` with weight ``A[i, j]``.

Same-instant convention (Mirollo & Strogatz's absorption): a unit that fires
at ``t`` ignores further pulses arriving at that same ``t``.
"""

from __future__ import annotations

import numpy as np

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..core.rng import RngLike
from ..engines import e5_point as E5


def _per_node(v, n: int, what: str) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"{what} must be a scalar or a length-{n} array")
    return a


def _result(run: E5.SpikeRun, params: dict) -> Result:
    return Result(final_state=run.final, times=run.times, trajectory={"unit": run.units},
                  states=run.observed,
                  meta={"stop": run.stop, "t_end": run.t_end, "t_eval": run.t_eval, "params": params})


# =========================================================================== PM-062
class _OscillatorUnits:
    def __init__(self, phase0, f, g):
        self.phase = np.array(phase0, dtype=float)
        self.n = self.phase.size
        self.f, self.g = f, g
        self.fired_at = np.full(self.n, -np.inf)

    def advance(self, i, dt):
        self.phase[i] += dt

    def time_to_fire(self, i):
        return max(0.0, 1.0 - self.phase[i])

    def receive(self, i, w, t):
        if self.fired_at[i] == t:
            return False  # absorbed: fired in this instant
        x = self.f(self.phase[i]) + w
        if x >= 1.0:
            return True
        self.phase[i] = self.g(x)
        return False

    def fire(self, i, t):
        self.phase[i] = 0.0
        self.fired_at[i] = t

    def observe(self, i):
        return self.phase[i]


@implements("PM-062", engine="E5")
class PulseCoupledOscillators(Model):
    """Pulse-coupled oscillators.

    Standard form (Mirollo & Strogatz, "Synchronization of pulse-coupled
    biological oscillators", SIAM J. Appl. Math. 50, 1645 (1990),
    https://doi.org/10.1137/0150098), on a network. Each oscillator has a
    phase ``phi`` rising at unit rate (period 1) and a state ``x = f(phi)``
    with ``f`` increasing, ``f(0) = 0``, ``f(1) = 1``. At ``phi = 1`` it fires
    and resets to 0. A spike of ``i`` raises ``x_j`` of each out-neighbour by
    ``eps * A[i, j]``; if that brings ``x_j`` to 1, ``j`` fires at once and is
    absorbed (it ignores further pulses in that instant). Pulses add.

    The phase curve is Mirollo-Strogatz's ``f(phi) = ln(1 + (e^b - 1) phi) / b``
    (concave for ``b > 0``; give ``b``) or any ``phase_curve=(f, g)`` with
    ``g = f^{-1}``. Weights must be non-negative (excitatory pulses).

    Analytic: ``"firing_map"`` - for two oscillators, the phase ``h(phi)`` of
    the one that just fired, immediately after the other fires, given the
    other's phase ``phi`` just after the first fired: ``h(phi) = g(eps +
    f(1 - phi))``, or 1 (absorption: synchrony) if ``eps + f(1 - phi) >= 1``.
    Mirollo-Strogatz's return map is ``h(h(phi))``; for concave ``f`` it
    drives almost every initial condition to synchrony.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset({"static"})

    def __init__(self, substrate, *, eps: float, b: float | None = None, phase_curve=None):
        super().__init__(substrate)
        if not (np.isfinite(eps) and eps >= 0):
            raise ValueError("eps must be finite and non-negative")
        if substrate.has_negative_weights():
            raise ValueError("pulse-coupled oscillators need non-negative (excitatory) weights")
        if (b is None) == (phase_curve is None):
            raise ValueError("give exactly one of b (Mirollo-Strogatz curve) or phase_curve=(f, g)")
        if b is not None:
            if not np.isfinite(b) or b == 0:
                raise ValueError("b must be finite and non-zero")
            eb = np.expm1(b)
            self.f = lambda p: np.log1p(eb * p) / b
            self.g = lambda x: np.expm1(b * x) / eb
        else:
            self.f, self.g = phase_curve
            for p in (0.0, 0.3, 1.0):
                if not np.isclose(self.g(self.f(p)), p, atol=1e-10):
                    raise ValueError("phase_curve g must invert f")
            if not (np.isclose(self.f(0.0), 0.0, atol=1e-12) and np.isclose(self.f(1.0), 1.0, atol=1e-12)):
                raise ValueError("phase curve must satisfy f(0) = 0 and f(1) = 1")
        self.eps, self.b = float(eps), (None if b is None else float(b))
        self.params = {"eps": self.eps, "b": self.b}

    def initial_state(self, *, phases=None, rng: RngLike | None = None) -> np.ndarray:
        """Explicit ``phases`` in ``[0, 1)``, or uniform random phases from ``rng``."""
        if (phases is None) == (rng is None):
            raise ValueError("give exactly one of phases, rng")
        if phases is None:
            from ..core.rng import as_generator
            return as_generator(rng).uniform(0, 1, self.n)
        p = _per_node(phases, self.n, "phases")
        if np.any(p < 0) or np.any(p >= 1):
            raise ValueError("phases must lie in [0, 1)")
        return p

    def simulate(self, state0, *, T: float, t_eval=None, max_spikes: int = 10_000_000) -> Result:
        units = _OscillatorUnits(_per_node(state0, self.n, "state0"), self.f, self.g)
        run = E5.event_queue(units, self.eps * self.substrate.adjacency(), T=T, t_eval=t_eval,
                             max_spikes=max_spikes)
        return _result(run, self.params)

    def analytic(self, quantity: str, *, phi=None):
        if quantity == "firing_map":
            x = self.eps + self.f(1.0 - np.asarray(phi, dtype=float))
            return np.where(x >= 1.0, 1.0, self.g(np.minimum(x, 1.0)))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== PM-071
class _LIFUnits:
    def __init__(self, v0, tau, theta, v_reset, t_ref, mu):
        self.v = np.array(v0, dtype=float)
        self.n = self.v.size
        self.tau, self.theta, self.v_reset, self.t_ref, self.mu = tau, theta, v_reset, t_ref, mu
        self.clock = np.zeros(self.n)
        self.ref_until = np.full(self.n, -np.inf)

    def advance(self, i, dt):
        t0 = self.clock[i]
        self.clock[i] = t0 + dt
        free = dt - max(0.0, min(dt, self.ref_until[i] - t0))  # time spent outside refractoriness
        if free > 0:
            mu = self.mu[i]
            self.v[i] = mu + (self.v[i] - mu) * np.exp(-free / self.tau)

    def time_to_fire(self, i):
        mu = self.mu[i]
        if mu <= self.theta:
            return np.inf
        wait = max(0.0, self.ref_until[i] - self.clock[i])
        return wait + self.tau * np.log((mu - self.v[i]) / (mu - self.theta))

    def receive(self, i, w, t):
        if t <= self.ref_until[i]:
            return False  # refractory (closed interval: includes the spike instant)
        self.v[i] += w
        return self.v[i] >= self.theta

    def fire(self, i, t):
        self.v[i] = self.v_reset
        self.ref_until[i] = t + self.t_ref

    def observe(self, i):
        return self.v[i]


@implements("PM-071", engine="E5")
class LIFNetwork(Model):
    """Leaky integrate-and-fire network with delta synapses.

    Standard form (Brunel, "Dynamics of sparsely connected networks of
    excitatory and inhibitory spiking neurons", J. Comput. Neurosci. 8, 183
    (2000), https://doi.org/10.1023/a:1008925309027)::

        tau dV_i/dt = -V_i + mu_i + tau sum_j A[j, i] sum_k delta(t - t_k^j - D)

    A spike of ``j`` raises ``V_i`` by ``A[j, i]`` (negative: inhibitory)
    after delay ``D`` (scalar or one per arc). When ``V_i`` reaches
    ``theta`` the neuron spikes, ``V_i`` is reset to ``v_reset`` and held
    there for ``t_ref``; input arriving during ``[t_spike, t_spike + t_ref]``
    is lost (closed interval, so with ``t_ref = 0`` pulses at the spike
    instant are absorbed). ``mu`` is a constant drive (Brunel's external
    input is Poisson: ``external_rate`` per neuron with jump
    ``external_weight``; then pass ``rng``). Deterministic without Poisson input.

    Analytic:

    * ``"isi"`` - interspike interval under constant drive ``mu > theta``
      and no input: ``t_ref + tau ln((mu - v_reset) / (mu - theta))``.
    * ``"subthreshold_moments"`` - mean and variance of ``V(t)`` from
      ``V(0) = v0`` under Poisson input alone, ignoring the threshold
      (Campbell's theorem): ``mean = v0 e^{-t/tau} + (mu + J nu tau)(1 - e^{-t/tau})``,
      ``var = J^2 nu tau (1 - e^{-2t/tau}) / 2``; arrays of shape ``(len(t), N)``.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset({"static"})

    def __init__(self, substrate, *, tau: float, theta: float, v_reset: float, t_ref: float = 0.0,
                 mu=0.0, delay=0.0, external_rate=0.0, external_weight: float = 0.0):
        super().__init__(substrate)
        if not (tau > 0 and np.isfinite(tau)) or not (t_ref >= 0 and np.isfinite(t_ref)):
            raise ValueError("tau must be positive and t_ref non-negative")
        if not (np.isfinite(theta) and np.isfinite(v_reset)) or v_reset >= theta:
            raise ValueError("need finite v_reset < theta")
        self.tau, self.theta, self.v_reset, self.t_ref = float(tau), float(theta), float(v_reset), float(t_ref)
        self.mu = _per_node(mu, self.n, "mu")
        self.delay = delay
        self.external_rate = _per_node(external_rate, self.n, "external_rate")
        self.external_weight = float(external_weight)
        self.params = {"tau": self.tau, "theta": self.theta, "v_reset": self.v_reset, "t_ref": self.t_ref,
                       "external_weight": self.external_weight}

    def initial_state(self, *, v=None, rng: RngLike | None = None, low: float | None = None,
                      high: float | None = None) -> np.ndarray:
        """Explicit potentials ``v``, or uniform on ``[low, high)`` (default
        ``[v_reset, theta)``) from ``rng``."""
        if (v is None) == (rng is None):
            raise ValueError("give exactly one of v, rng")
        if v is None:
            from ..core.rng import as_generator
            lo = self.v_reset if low is None else low
            hi = self.theta if high is None else high
            v = as_generator(rng).uniform(lo, hi, self.n)
        v = _per_node(v, self.n, "v")
        if np.any(v >= self.theta):
            raise ValueError("initial potentials must lie below theta")
        return v

    def simulate(self, state0, *, T: float, rng: RngLike | None = None, t_eval=None,
                 max_spikes: int = 10_000_000) -> Result:
        units = _LIFUnits(_per_node(state0, self.n, "state0"), self.tau, self.theta, self.v_reset,
                          self.t_ref, self.mu)
        run = E5.event_queue(units, self.substrate.adjacency(), T=T, delays=self.delay, rng=rng,
                             external_rate=self.external_rate, external_weight=self.external_weight,
                             t_eval=t_eval, max_spikes=max_spikes)
        return _result(run, self.params)

    def analytic(self, quantity: str, *, t=None, v0=None):
        if quantity == "isi":
            mu = self.mu
            with np.errstate(divide="ignore", invalid="ignore"):
                isi = self.t_ref + self.tau * np.log((mu - self.v_reset) / (mu - self.theta))
            return np.where(mu > self.theta, isi, np.inf)
        if quantity == "subthreshold_moments":
            if t is None or v0 is None:
                raise ValueError("give t and v0")
            e = np.exp(-np.asarray(t, dtype=float)[..., None] / self.tau)  # (len(t), N)
            J, nu = self.external_weight, self.external_rate
            mean = v0 * e + (self.mu + J * nu * self.tau) * (1 - e)
            var = J ** 2 * nu * self.tau * (1 - e ** 2) / 2
            return mean, var
        raise ValueError(f"unknown analytic quantity {quantity!r}")
