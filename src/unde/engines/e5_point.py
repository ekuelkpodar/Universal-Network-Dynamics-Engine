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

The "event-queue" half of E5 (scheduled-event simulation for spiking models)
is not built yet.
"""

from __future__ import annotations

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
