"""E5 Point process.

Multivariate point processes given by conditional intensities. A model
supplies an :class:`IntensityRule`, a stateful object that the engine drives
forward through an event sequence::

    reset(history)              absorb the events at or before history.t0
    intensities(t)  -> (n,)     lambda_i(t) for t >= the last event, given no event since
    upper_bound(t)  -> (M, t_v) sum_i lambda_i(s) <= M for all s in [t, t_v)
    compensator(t0, t1) -> (n,) integral of lambda_i over [t0, t1], no events inside
    on_event(t, stream)         record an event

On top of that interface the engine provides, for any rule:

* :func:`thinning` - Ogata's (1981) modified thinning simulation;
* :func:`log_likelihood` - ``sum_k log lambda_{s_k}(t_k) - sum_i Lambda_i(t0, T)``;
* :func:`rescaled_intervals` - compensator increments between consecutive
  events of each stream (i.i.d. Exp(1) under the model: the time-rescaling theorem);
* :func:`fit_mle` - maximum likelihood over a parameter vector, with standard
  errors from the numerical Hessian.

:class:`LinearExcitation` is the generic linear self-exciting rule
``lambda_i(t) = m(t) * (mu_i + sum_j K[i, j] sum_{t_k^j < t} phi(t - t_k^j))``
with an optional piecewise-constant modulation ``m`` that may change only at
events. It has an O(nnz(K)) recursion for the exponential kernel and a
history-sum evaluation for any other kernel.

The event-queue half, :func:`event_queue`, simulates networks of pulse-coupled
units exactly (no time step). A model supplies :class:`PulseUnits`, units
whose state evolves deterministically and exactly between events::

    advance(i, dt)              evolve unit i by dt with no input
    time_to_fire(i) -> float    time until unit i reaches threshold with no input (inf: never)
    receive(i, w, t) -> bool    apply a pulse of weight w at time t; True if i reaches threshold now
    fire(i, t)                  reset unit i after it spikes at time t
    observe(i) -> float         an observable of unit i's current state (for snapshots)

and the engine schedules threshold crossings, spike deliveries along arcs
(with per-arc delays) and exogenous Poisson input in a priority queue.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import optimize, sparse

from ..core.events import EventHistory
from ..core.kernels import ExponentialKernel, Kernel
from ..core.rng import RngLike, as_generator


@runtime_checkable
class IntensityRule(Protocol):
    n_streams: int

    def reset(self, history: EventHistory) -> None: ...
    def intensities(self, t: float) -> np.ndarray: ...
    def upper_bound(self, t: float) -> tuple[float, float]: ...
    def compensator(self, t0: float, t1: float) -> np.ndarray: ...
    def on_event(self, t: float, stream: int) -> None: ...


# =========================================================================== linear rule
Modulation = Callable[[np.ndarray], np.ndarray | float]


class LinearExcitation:
    """``lambda_i(t) = m_i * (mu_i + sum_j K[i, j] sum_{t_k^j < t} phi(t - t_k^j))``.

    ``K[i, j] >= 0`` is the excitation of stream ``i`` by events on stream
    ``j``; ``phi`` integrates to 1. ``modulation(counts)`` maps the per-stream
    event counts so far (history included) to the factors ``m_i >= 0``; it is
    re-evaluated after every event and is constant between events, so
    intensities stay non-increasing between events and thinning bounds hold.
    """

    def __init__(self, mu, K, kernel: Kernel, modulation: Modulation | None = None):
        K = sparse.csr_array(K, dtype=float)
        n = K.shape[0]
        if K.shape != (n, n):
            raise ValueError("K must be square")
        mu = np.broadcast_to(np.asarray(mu, dtype=float), (n,)).copy()
        if (mu < 0).any() or not np.all(np.isfinite(mu)):
            raise ValueError("mu must be finite and non-negative")
        if (K.data < 0).any():
            raise ValueError("K must be non-negative")
        if not kernel.monotone:
            raise ValueError("thinning needs a non-increasing kernel")
        self.n_streams = n
        self.mu, self.K, self.kernel, self.modulation = mu, K, kernel, modulation
        self._exp = isinstance(kernel, ExponentialKernel)

    # ------------------------------------------------------------------ state
    def reset(self, history: EventHistory) -> None:
        if history.n_streams != self.n_streams:
            raise ValueError("history has the wrong number of streams")
        h = history.history()
        self._counts = np.bincount(h.streams, minlength=self.n_streams).astype(float)
        self._t_last = history.t0
        if self._exp:
            b = self.kernel.beta
            self._exc = np.bincount(h.streams, weights=b * np.exp(-b * (history.t0 - h.times)),
                                    minlength=self.n_streams)
        else:
            cap = max(64, 2 * len(h))
            self._ht = np.empty(cap)
            self._hs = np.empty(cap, dtype=np.int64)
            self._len = len(h)
            self._ht[: self._len] = h.times
            self._hs[: self._len] = h.streams
        self._update_factor()

    def _update_factor(self):
        if self.modulation is None:
            self._m = 1.0
        else:
            m = np.broadcast_to(np.asarray(self.modulation(self._counts), dtype=float), (self.n_streams,))
            if (m < 0).any():
                raise ValueError("modulation must be non-negative")
            self._m = m

    def _excitation(self, t: float) -> np.ndarray:
        """``v_j(t) = sum_k phi(t - t_k^j)`` per source stream."""
        if self._exp:
            return self._exc * np.exp(-self.kernel.beta * (t - self._t_last))
        ht, hs = self._ht[: self._len], self._hs[: self._len]
        return np.bincount(hs, weights=self.kernel.pdf(t - ht), minlength=self.n_streams)

    # ------------------------------------------------------------------ interface
    def intensities(self, t: float) -> np.ndarray:
        return self._m * (self.mu + self.K @ self._excitation(t))

    def upper_bound(self, t: float) -> tuple[float, float]:
        return float(self.intensities(t).sum()), np.inf

    def compensator(self, t0: float, t1: float) -> np.ndarray:
        if t1 < t0:
            raise ValueError("t1 < t0")
        if self._exp:
            b = self.kernel.beta
            v = self._exc * np.exp(-b * (t0 - self._t_last)) * (-np.expm1(-b * (t1 - t0))) / b
        else:
            ht, hs = self._ht[: self._len], self._hs[: self._len]
            w = self.kernel.cdf(t1 - ht) - self.kernel.cdf(t0 - ht)
            v = np.bincount(hs, weights=w, minlength=self.n_streams)
        return self._m * (self.mu * (t1 - t0) + self.K @ v)

    def on_event(self, t: float, stream: int) -> None:
        if t < self._t_last:
            raise ValueError("events must be processed in time order")
        if self._exp:
            b = self.kernel.beta
            self._exc = self._exc * np.exp(-b * (t - self._t_last))
            self._exc[stream] += b
        else:
            if self._len == self._ht.size:
                self._ht = np.resize(self._ht, 2 * self._ht.size)
                self._hs = np.resize(self._hs, 2 * self._hs.size)
            self._ht[self._len] = t
            self._hs[self._len] = stream
            self._len += 1
        self._t_last = t
        self._counts[stream] += 1
        self._update_factor()


# =========================================================================== simulation
@dataclass
class PointRun:
    events: EventHistory   # history + simulated events, same t0
    T: float
    n_candidates: int
    stop_reason: str       # "T", "quiescent" (zero intensity forever) or "max_events"


def thinning(rule: IntensityRule, history: EventHistory, T: float, *, rng: RngLike,
             max_events: int = 1_000_000) -> PointRun:
    """Ogata's modified thinning on ``(history.t0, T]``."""
    gen = as_generator(rng)
    if not T >= history.t0:
        raise ValueError("T must be >= history.t0")
    rule.reset(history)
    t = history.t0
    times, streams = [], []
    n_cand = 0
    reason = "T"
    while True:
        if len(times) >= max_events:
            reason = "max_events"
            break
        M, t_valid = rule.upper_bound(t)
        if not M > 0:
            if np.isinf(t_valid):
                reason = "quiescent"
                break
            t = t_valid
            continue
        s = t + gen.exponential(1.0 / M)
        if s > T:
            break
        if s > t_valid:
            t = t_valid
            continue
        n_cand += 1
        lam = rule.intensities(s)
        tot = float(lam.sum())
        if tot > M * (1 + 1e-9):
            raise RuntimeError(f"upper bound violated: lambda={tot} > M={M}")
        u = gen.random() * M
        if u < tot:
            cum = np.cumsum(lam)
            k = min(int(np.searchsorted(cum, u, side="right")), rule.n_streams - 1)
            rule.on_event(s, k)
            times.append(s)
            streams.append(k)
        t = s
    h = history.history()
    ev = EventHistory(np.concatenate([h.times, times]), np.concatenate([h.streams, streams]).astype(np.int64),
                      history.n_streams, history.t0, _check=False)
    return PointRun(events=ev, T=float(T), n_candidates=n_cand, stop_reason=reason)


# =========================================================================== likelihood
def _replay(rule: IntensityRule, events: EventHistory, T: float, per_stream_intervals: bool):
    times, streams = events.observed()
    if times.size and times[-1] > T:
        raise ValueError("events after T")
    rule.reset(events)
    n = rule.n_streams
    t_prev = events.t0
    loglam = np.empty(times.size)
    comp_total = np.zeros(n)
    since_last = np.zeros(n)                       # compensator since each stream's last event
    intervals: list[list[float]] = [[] for _ in range(n)]
    for k, (t, s) in enumerate(zip(times, streams)):
        c = rule.compensator(t_prev, t)
        comp_total += c
        if per_stream_intervals:
            since_last += c
            intervals[s].append(since_last[s])
            since_last[s] = 0.0
        loglam[k] = np.log(rule.intensities(t)[s])  # left limit: event k not yet recorded
        rule.on_event(t, int(s))
        t_prev = t
    comp_total += rule.compensator(t_prev, T)
    return loglam, comp_total, [np.asarray(x) for x in intervals]


def log_likelihood(rule: IntensityRule, events: EventHistory, T: float) -> float:
    """Log-likelihood of the events in ``(t0, T]`` given those at or before ``t0``."""
    with np.errstate(divide="ignore"):
        loglam, comp, _ = _replay(rule, events, T, False)
    return float(loglam.sum() - comp.sum())


def rescaled_intervals(rule: IntensityRule, events: EventHistory, T: float) -> list[np.ndarray]:
    """Per stream, ``Lambda_i(t_{k-1}^i, t_k^i)`` for consecutive events of stream
    ``i`` (the first interval starts at ``t0``). Under the model these are
    i.i.d. Exp(1) (time-rescaling theorem, Brown et al. 2002)."""
    _, _, iv = _replay(rule, events, T, True)
    return iv


@dataclass
class MLEResult:
    theta: np.ndarray
    names: tuple[str, ...]
    loglik: float
    se: np.ndarray        # NaN where the Hessian is not positive definite or theta is on a bound
    cov: np.ndarray
    success: bool
    message: str
    n_events: int

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.theta))


def _hessian(f, x, rel=1e-4):
    x = np.asarray(x, dtype=float)
    h = rel * np.maximum(np.abs(x), 1e-3)
    n = x.size
    H = np.empty((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def fit_mle(make_rule: Callable[[np.ndarray], IntensityRule], events: EventHistory, T: float,
            theta0: Sequence[float], bounds: Sequence[tuple[float | None, float | None]],
            names: Sequence[str]) -> MLEResult:
    """Maximise :func:`log_likelihood` over ``theta`` (L-BFGS-B within ``bounds``).

    Standard errors come from the inverse of the numerical Hessian of the
    negative log-likelihood at the optimum; parameters within 1e-6 (relative)
    of a bound get NaN.
    """
    theta0 = np.asarray(theta0, dtype=float)

    def nll(th):
        try:
            v = -log_likelihood(make_rule(th), events, T)
        except ValueError:
            return np.inf
        return v if np.isfinite(v) else 1e300

    res = optimize.minimize(nll, theta0, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
    th = res.x
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in bounds])
    hi = np.array([b[1] if b[1] is not None else np.inf for b in bounds])
    def near(b):
        return np.isfinite(b) & (np.abs(th - b) <= 1e-6 * np.maximum(1, np.abs(np.where(np.isfinite(b), b, 0))))
    on_bound = near(lo) | near(hi)
    se = np.full(th.size, np.nan)
    cov = np.full((th.size, th.size), np.nan)
    free = ~on_bound
    if free.any():
        def nll_free(x):
            full = th.copy()
            full[free] = x
            return nll(full)
        H = _hessian(nll_free, th[free])
        try:
            np.linalg.cholesky(H)
            C = np.linalg.inv(H)
            cov[np.ix_(free, free)] = C
            se[free] = np.sqrt(np.diag(C))
        except np.linalg.LinAlgError:
            pass
    return MLEResult(theta=th, names=tuple(names), loglik=-float(res.fun), se=se, cov=cov,
                     success=bool(res.success), message=str(res.message),
                     n_events=int(events.observed()[0].size))


# =========================================================================== event queue
@runtime_checkable
class PulseUnits(Protocol):
    n: int

    def advance(self, i: int, dt: float) -> None: ...
    def time_to_fire(self, i: int) -> float: ...
    def receive(self, i: int, w: float, t: float) -> bool: ...
    def fire(self, i: int, t: float) -> None: ...
    def observe(self, i: int) -> float: ...


@dataclass
class SpikeRun:
    times: np.ndarray             # spike times, non-decreasing
    units: np.ndarray             # spiking unit of each spike
    stop: str                     # "T" or "max_spikes"
    t_end: float
    final: np.ndarray             # unit observables at t_end
    t_eval: np.ndarray | None
    observed: np.ndarray | None   # (len(t_eval), n) unit observables at t_eval

    def of(self, i: int) -> np.ndarray:
        """Spike times of unit ``i``."""
        return self.times[self.units == i]


_OBSERVE, _FIRE, _DELIVER, _EXT = -1, 0, 1, 2  # same-time order: observe first


def event_queue(units: PulseUnits, synapses, *, T: float, delays=0.0, rng: RngLike | None = None,
                external_rate=0.0, external_weight=0.0, t_eval=None,
                max_spikes: int = 10_000_000) -> SpikeRun:
    """Exact event-driven simulation of pulse-coupled units on ``[0, T]``.

    ``synapses`` is a sparse ``(n, n)`` matrix: a spike of ``i`` delivers a
    pulse of weight ``synapses[i, j]`` to ``j`` after ``delays`` (a scalar or
    an array aligned with the CSR ``data`` of ``synapses``). Zero-delay pulses
    are delivered in the same instant, in firing order; a unit fires at most
    once per instant (a unit that has fired at ``t`` is handed later pulses at
    ``t`` like any other, and the model decides what they do). Each unit also
    receives independent Poisson input at ``external_rate`` (scalar or per
    unit) with weight ``external_weight``; this needs ``rng``.

    ``t_eval`` gives times at which every unit's ``observe()`` is recorded
    (after all events at earlier times, before events at exactly that time).
    """
    n = int(units.n)
    S = sparse.csr_array(synapses, dtype=float)
    if S.shape != (n, n):
        raise ValueError(f"synapses must be ({n}, {n})")
    d = np.broadcast_to(np.asarray(delays, dtype=float), S.data.shape).copy() if np.ndim(delays) == 0 \
        else np.asarray(delays, dtype=float)
    if d.shape != S.data.shape or np.any(d < 0) or not np.all(np.isfinite(d)):
        raise ValueError("delays must be a non-negative scalar or one value per synapse")
    if not (np.isfinite(T) and T > 0):
        raise ValueError("T must be finite and positive")
    ext = np.broadcast_to(np.asarray(external_rate, dtype=float), (n,)).copy()
    if np.any(ext < 0) or not np.all(np.isfinite(ext)):
        raise ValueError("external_rate must be finite and non-negative")
    gen = as_generator(rng) if ext.any() else None

    last = np.zeros(n)          # time each unit's state is current at
    version = np.zeros(n, dtype=np.int64)
    fired_at = np.full(n, -np.inf)
    queue: list = []
    seq = 0

    def push(t, kind, i, payload=0.0, ver=0):
        nonlocal seq
        heapq.heappush(queue, (t, kind, seq, i, payload, ver))
        seq += 1

    def sync(i, t):
        if t > last[i]:
            units.advance(i, t - last[i])
            last[i] = t

    def predict(i):
        version[i] += 1
        tf = last[i] + units.time_to_fire(i)
        if tf <= T:
            push(tf, _FIRE, i, ver=version[i])

    for i in range(n):
        predict(i)
        if ext[i] > 0:
            push(gen.exponential(1.0 / ext[i]), _EXT, i)
    t_eval = None if t_eval is None else np.asarray(t_eval, dtype=float)
    if t_eval is not None:
        if np.any(np.diff(t_eval) < 0) or (t_eval.size and (t_eval[0] < 0 or t_eval[-1] > T)):
            raise ValueError("t_eval must be non-decreasing within [0, T]")
        observed = np.empty((t_eval.size, n))
        for k, te in enumerate(t_eval):
            push(te, _OBSERVE, k)
    spikes_t, spikes_i = [], []
    stop = "T"

    def spike(i, t):
        """Unit i fires at t; deliver zero-delay pulses depth-first in firing order."""
        pending = [i]
        while pending:
            j = pending.pop(0)
            if fired_at[j] == t:
                continue
            fired_at[j] = t
            spikes_t.append(t)
            spikes_i.append(j)
            units.fire(j, t)
            lo, hi = S.indptr[j], S.indptr[j + 1]
            for tgt, w, dl in zip(S.indices[lo:hi], S.data[lo:hi], d[lo:hi]):
                if dl == 0:
                    sync(tgt, t)
                    if units.receive(tgt, w, t) and fired_at[tgt] != t:
                        pending.append(tgt)
                    else:
                        predict(tgt)
                elif t + dl <= T:
                    push(t + dl, _DELIVER, int(tgt), w)
            predict(j)

    while queue:
        t, kind, _, i, payload, ver = heapq.heappop(queue)
        if t > T:
            break
        if kind == _OBSERVE:
            for j in range(n):
                sync(j, t)
                observed[i, j] = units.observe(j)
            continue
        if kind == _FIRE:
            if ver != version[i]:
                continue  # stale prediction
            sync(i, t)
            spike(i, t)
        else:
            w = payload if kind == _DELIVER else float(external_weight)
            if kind == _EXT:
                push(t + gen.exponential(1.0 / ext[i]), _EXT, i)
            sync(i, t)
            if units.receive(i, w, t) and fired_at[i] != t:
                spike(i, t)
            else:
                predict(i)
        if len(spikes_t) >= max_spikes:
            stop = "max_spikes"
            break
    t_end = T if stop == "T" else spikes_t[-1]
    for j in range(n):
        sync(j, t_end)
    final = np.array([units.observe(j) for j in range(n)])
    if t_eval is not None and stop != "T":
        observed[t_eval > t_end] = np.nan
    return SpikeRun(times=np.asarray(spikes_t), units=np.asarray(spikes_i, dtype=np.int64), stop=stop,
                    t_end=t_end, final=final, t_eval=t_eval,
                    observed=observed if t_eval is not None else None)
