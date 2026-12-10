"""Family Q, self-exciting point processes, on engine E5."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import lambertw

from ..core.binding import implements
from ..core.events import EventHistory
from ..core.kernels import ExponentialKernel, Kernel
from ..core.model import Capability, Model, Result
from ..core.rng import RngLike
from ..engines import e3_linear as E3
from ..engines import e5_point as E5
from ..substrates import StaticGraph


def _result(run: E5.PointRun, params: dict) -> Result:
    t, s = run.events.observed()
    return Result(
        final_state=run.events.counts(), times=t, trajectory={"stream": s},
        meta={"events": run.events, "T": run.T, "stop_reason": run.stop_reason,
              "n_candidates": run.n_candidates, "params": params},
    )


def _history(n_streams: int, history, t0: float) -> EventHistory:
    if history is None:
        return EventHistory.empty(n_streams, t0)
    if isinstance(history, EventHistory):
        if history.n_streams != n_streams:
            raise ValueError(f"history must have {n_streams} streams")
        return history
    times, streams = history
    return EventHistory(times, streams, n_streams, t0)


# =========================================================================== Hawkes
@implements("PM-094", engine="E5")
class Hawkes(Model):
    """Multivariate Hawkes process on a network, one event stream per node.

    Standard form (Hawkes, "Spectra of some self-exciting and mutually
    exciting point processes", Biometrika 58, 83 (1971),
    https://doi.org/10.1093/biomet/58.1.83)::

        lambda_i(t) = mu_i + sum_j K[i, j] sum_{t_k^j < t} phi(t - t_k^j),
        K[i, j] = alpha * A[j, i]

    so an event at node ``j`` excites node ``i`` along the arc ``j -> i``;
    self-loops give self-excitation. ``phi`` is a normalised kernel
    (:mod:`unde.core.kernels`), so ``K[i, j]`` is the expected number of
    direct offspring on ``i`` of one event on ``j``, and the branching ratio is
    ``rho(K)``. Hawkes' own ``a exp(-b u)`` kernel is ``alpha = a / b`` with
    ``ExponentialKernel(b)``. :meth:`univariate` builds the one-stream case
    (the merged draft entry #139).

    Parameters: ``mu`` (baseline, scalar or per node), ``alpha`` (scale of the
    influence matrix), ``kernel``.

    Analytic results:

    * ``"branching_ratio"`` - ``rho(K)``; stationary iff < 1.
    * ``"stationary_rate"`` - ``(I - K)^{-1} mu``.
    * ``"expected_intensity"`` / ``"expected_count"`` (exponential kernel,
      no history before ``t0 = 0``) - exact ``E[lambda(t)]`` and
      ``E[N(t)]`` from the linear ODE ``dy/dt = beta (K - I) y + beta K mu``,
      ``y = E[lambda] - mu``.

    Fit: maximum likelihood of ``mu`` (same shape as the model's), ``alpha``
    and the kernel parameters, starting from the model's current values.
    """

    capabilities = frozenset({Capability.ANALYTIC, Capability.FIT})

    def __init__(self, substrate, *, mu, alpha: float, kernel: Kernel):
        super().__init__(substrate)
        if substrate.has_negative_weights():
            raise ValueError("Hawkes needs non-negative edge weights")
        if not (np.isfinite(alpha) and alpha >= 0):
            raise ValueError("alpha must be finite and non-negative")
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be a unde.core.kernels.Kernel")
        mu_arr = np.asarray(mu, dtype=float)
        if mu_arr.ndim == 0:
            self._mu_scalar = True
            self.mu = np.full(self.n, float(mu_arr))
        elif mu_arr.shape == (self.n,):
            self._mu_scalar = False
            self.mu = mu_arr.copy()
        else:
            raise ValueError(f"mu must be a scalar or have length {self.n}")
        if (self.mu < 0).any() or not np.all(np.isfinite(self.mu)):
            raise ValueError("mu must be finite and non-negative")
        self.alpha = float(alpha)
        self.kernel = kernel
        self.K = sparse.csr_array(self.alpha * substrate.adjacency().T)
        self.params = {"mu": float(self.mu[0]) if self._mu_scalar else self.mu.copy(),
                       "alpha": self.alpha, "kernel": kernel}

    @classmethod
    def univariate(cls, *, mu: float, alpha: float, kernel: Kernel) -> "Hawkes":
        """One self-exciting stream: a single node with a unit self-loop."""
        return cls(StaticGraph(np.array([[1.0]]), directed=True), mu=mu, alpha=alpha, kernel=kernel)

    def rule(self) -> E5.LinearExcitation:
        return E5.LinearExcitation(self.mu, self.K, self.kernel)

    # ------------------------------------------------------------------ core
    def initial_state(self, *, history=None, t0: float = 0.0) -> EventHistory:
        """Past events to condition on: an EventHistory, ``(times, streams)``
        with all times ``<= t0``, or None for an empty past."""
        h = _history(self.n, history, t0)
        if h.observed()[0].size:
            raise ValueError("initial history must not contain events after t0")
        return h

    def simulate(self, state0: EventHistory, *, T: float, rng: RngLike,
                 max_events: int = 1_000_000) -> Result:
        """Simulate on ``(t0, T]`` by Ogata thinning.

        ``final_state`` holds the simulated event counts per node; ``times``
        and ``trajectory["stream"]`` the simulated events; ``meta["events"]``
        the full EventHistory (history included).
        """
        run = E5.thinning(self.rule(), state0, T, rng=rng, max_events=max_events)
        return _result(run, self.params)

    # ------------------------------------------------------------------ inference
    def log_likelihood(self, events: EventHistory, T: float) -> float:
        return E5.log_likelihood(self.rule(), events, T)

    def rescaled_intervals(self, events: EventHistory, T: float) -> list[np.ndarray]:
        """Compensator increments per node; i.i.d. Exp(1) if the model is right."""
        return E5.rescaled_intervals(self.rule(), events, T)

    def _theta(self):
        mu = [self.mu[0]] if self._mu_scalar else list(self.mu)
        mu_names = ["mu"] if self._mu_scalar else [f"mu_{i}" for i in range(self.n)]
        theta = np.array(mu + [self.alpha, *self.kernel.params])
        names = mu_names + ["alpha", *self.kernel.param_names]
        bounds = [(1e-10, None)] * len(mu) + [(0.0, None)] + self.kernel.bounds()
        return theta, names, bounds

    def _with_theta(self, th) -> "Hawkes":
        k = 1 if self._mu_scalar else self.n
        mu = th[0] if self._mu_scalar else th[:k]
        return type(self)(self.substrate, mu=mu, alpha=th[k], kernel=self.kernel.with_params(*th[k + 1:]))

    def fit(self, events: EventHistory, T: float) -> tuple["Hawkes", E5.MLEResult]:
        """Maximum-likelihood estimate; returns ``(fitted_model, MLEResult)``."""
        if events.n_streams != self.n:
            raise ValueError(f"events must have {self.n} streams")
        theta0, names, bounds = self._theta()
        res = E5.fit_mle(lambda th: self._with_theta(th).rule(), events, T, theta0, bounds, names)
        return self._with_theta(res.theta), res

    # ------------------------------------------------------------------ analytic
    def analytic(self, quantity: str, *, t=None):
        if quantity == "branching_ratio":
            return E3.spectral_radius(self.K) if self.K.nnz else 0.0
        if quantity == "stationary_rate":
            br = self.analytic("branching_ratio")
            if br >= 1:
                raise ValueError(f"not stationary: branching ratio {br:.4g} >= 1")
            return E3.solve(self.K, self.mu)
        if quantity in ("expected_intensity", "expected_count"):
            if not isinstance(self.kernel, ExponentialKernel):
                raise ValueError(f"{quantity} is available for the exponential kernel only")
            if t is None:
                raise ValueError(f"{quantity} needs t")
            n, b = self.n, self.kernel.beta
            I = sparse.identity(n, format="csr")
            Z = sparse.csr_array((n, n))
            drift = (b * (self.K @ self.mu)).reshape(-1, 1)
            G = sparse.block_array([
                [b * (self.K - I), Z, drift],
                [I, Z, self.mu.reshape(-1, 1)],
                [sparse.csr_array((1, n)), sparse.csr_array((1, n)), sparse.csr_array((1, 1))],
            ], format="csr")
            z0 = np.zeros(2 * n + 1)
            z0[-1] = 1.0
            ts = np.atleast_1d(np.asarray(t, dtype=float))
            Zt = E3.propagate(G, z0, ts)
            out = (self.mu + Zt[:, :n]) if quantity == "expected_intensity" else Zt[:, n:2 * n]
            return out[0] if np.ndim(t) == 0 else out
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== HawkesN
@implements("PM-146", engine="E5")
class HawkesN(Model):
    """HawkesN: a Hawkes process in a finite population.

    Standard form (Rizoiu, Mishra, Kong, Carman & Xie, "SIR-Hawkes: linking
    epidemic models and Hawkes processes to model diffusions in finite
    populations", WWW 2018, https://doi.org/10.1145/3178876.3186108)::

        lambda(t) = (1 - N_t / N) * (mu + kappa * sum_{t_j < t} phi(t - t_j))

    with population size ``N``, branching factor ``kappa`` and ``N_t`` the
    number of events so far, history included (each event uses up one member
    of the population). The paper uses ``mu = 0`` and
    ``phi(t) = theta exp(-theta t)``; any normalised kernel is accepted.

    Population-level: the workbook lists no substrate for PM-146, so this
    model takes none and has a single stream.

    Link to SIR (exponential kernel): HawkesN's intensity is the SIR infection
    rate ``beta S I / N`` with ``I`` replaced by its expectation over the
    recovery times, for ``kappa = beta / gamma`` and ``theta = gamma``. The two
    share the mean-field equations, so for large ``N`` the final event
    fraction obeys the Kermack-McKendrick final-size equation with
    ``R0 = kappa``. As ``N -> inf`` HawkesN becomes the Hawkes process (PM-094).

    Analytic: ``"sir_parameters"`` (``{"beta": kappa theta, "gamma": theta}``,
    exponential kernel), ``"final_size"`` (large-N final fraction of the
    population with an event, given an initial fraction ``i0``; ``mu = 0``,
    exponential kernel).

    Fit: maximum likelihood of ``kappa``, the kernel parameters and ``mu``
    (only if the model's ``mu > 0``; ``mu = 0`` stays fixed); ``N`` is fixed.
    """

    capabilities = frozenset({Capability.ANALYTIC, Capability.FIT})
    substrate_kinds = frozenset()

    def __init__(self, *, N: int, kappa: float, kernel: Kernel, mu: float = 0.0):
        super().__init__(None)
        if int(N) != N or N < 1:
            raise ValueError("N must be a positive integer")
        if not (np.isfinite(kappa) and kappa >= 0):
            raise ValueError("kappa must be finite and non-negative")
        if not (np.isfinite(mu) and mu >= 0):
            raise ValueError("mu must be finite and non-negative")
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be a unde.core.kernels.Kernel")
        self.N, self.kappa, self.kernel, self.mu = int(N), float(kappa), kernel, float(mu)
        self.params = {"N": self.N, "kappa": self.kappa, "mu": self.mu, "kernel": kernel}

    @property
    def n(self) -> int:
        return 1

    def rule(self) -> E5.LinearExcitation:
        N = self.N
        return E5.LinearExcitation(self.mu, np.array([[self.kappa]]), self.kernel,
                                   modulation=lambda counts: max(0.0, 1.0 - counts.sum() / N))

    def initial_state(self, *, n_initial: int | None = None, history=None, t0: float = 0.0) -> EventHistory:
        """``n_initial`` events at time ``t0`` (the initial infections), or an
        explicit history of event times ``<= t0``."""
        if (n_initial is None) == (history is None):
            raise ValueError("give exactly one of n_initial, history")
        if n_initial is not None:
            if not 0 <= n_initial <= self.N:
                raise ValueError(f"n_initial must be in [0, {self.N}]")
            return EventHistory(np.full(n_initial, float(t0)), np.zeros(n_initial, dtype=np.int64), 1, t0)
        h = history if isinstance(history, EventHistory) else EventHistory(history, np.zeros(len(history), dtype=np.int64), 1, t0)
        if h.n_streams != 1 or h.observed()[0].size or len(h) > self.N:
            raise ValueError("history must be one stream, all times <= t0, at most N events")
        return h

    def simulate(self, state0: EventHistory, *, T: float = np.inf, rng: RngLike,
                 max_events: int = 1_000_000) -> Result:
        """Simulate on ``(t0, T]``. The intensity reaches zero once ``N``
        events have occurred, so ``T`` may be infinite."""
        run = E5.thinning(self.rule(), state0, T, rng=rng, max_events=max_events)
        res = _result(run, self.params)
        res.trajectory["cumulative"] = len(state0) + np.arange(1, res.times.size + 1)
        return res

    def log_likelihood(self, events: EventHistory, T: float) -> float:
        return E5.log_likelihood(self.rule(), events, T)

    def rescaled_intervals(self, events: EventHistory, T: float) -> np.ndarray:
        return E5.rescaled_intervals(self.rule(), events, T)[0]

    def fit(self, events: EventHistory, T: float) -> tuple["HawkesN", E5.MLEResult]:
        fit_mu = self.mu > 0
        theta0 = ([self.mu] if fit_mu else []) + [self.kappa, *self.kernel.params]
        names = (["mu"] if fit_mu else []) + ["kappa", *self.kernel.param_names]
        bounds = ([(1e-10, None)] if fit_mu else []) + [(0.0, None)] + self.kernel.bounds()

        def build(th):
            k = 1 if fit_mu else 0
            return HawkesN(N=self.N, kappa=th[k], kernel=self.kernel.with_params(*th[k + 1:]),
                           mu=th[0] if fit_mu else 0.0)

        res = E5.fit_mle(lambda th: build(th).rule(), events, T, theta0, bounds, names)
        return build(res.theta), res

    def analytic(self, quantity: str, *, i0: float | None = None):
        if not isinstance(self.kernel, ExponentialKernel):
            raise ValueError("HawkesN analytic results need the exponential kernel")
        theta = self.kernel.beta
        if quantity == "sir_parameters":
            return {"beta": self.kappa * theta, "gamma": theta}
        if quantity == "final_size":
            if self.mu != 0:
                raise ValueError("final_size assumes mu = 0")
            if i0 is None or not 0 <= i0 <= 1:
                raise ValueError("final_size needs i0 in [0, 1]")
            R0, s0 = self.kappa, 1.0 - i0
            if R0 == 0:
                return i0
            return 1.0 + float(np.real(lambertw(-R0 * s0 * np.exp(-R0), 0))) / R0
        raise ValueError(f"unknown analytic quantity {quantity!r}")
