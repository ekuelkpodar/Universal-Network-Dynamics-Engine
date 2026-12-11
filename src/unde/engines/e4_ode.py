"""E4 ODE and map integrator.

Deterministic nonlinear dynamics, with no model semantics. A model supplies a
vector field ``rhs(t, x) -> dx/dt`` (or a map ``f(x) -> x_next``); the engine
supplies:

* :func:`integrate` - adaptive integration of ``dx/dt = rhs(t, x)`` with
  ``scipy.integrate.solve_ivp`` (DOP853 by default), optional terminal events;
* :func:`iterate_map` - ``x_{n+1} = f(x_n)``;
* :func:`fixed_point` - a root of ``rhs(x)`` (flow) or of ``f(x) - x`` (map),
  with the eigenvalues of the Jacobian there for linear stability;
* :func:`jacobian_fd` - central finite-difference Jacobian;
* :func:`map_lyapunov` - largest Lyapunov exponent of a map along an orbit,
  from tangent-vector iteration with renormalisation.

Integration failures raise; they are never returned as a silently truncated run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import integrate as _integrate
from scipy import optimize as _optimize

Rhs = Callable[[float, np.ndarray], np.ndarray]
Map = Callable[[np.ndarray], np.ndarray]


class IntegrationError(RuntimeError):
    pass


# =========================================================================== flows
@dataclass
class ODERun:
    t: np.ndarray                 # output times (those reached before a terminal event)
    x: np.ndarray                 # (len(t), n) states at t
    stop: str                     # "T" (reached the last time) or "event"
    t_events: list[np.ndarray]    # event times, one array per event function
    x_events: list[np.ndarray]    # states at the event times
    nfev: int
    method: str

    @property
    def final(self) -> np.ndarray:
        return self.x[-1]


def integrate(rhs: Rhs, x0, times, *, method: str = "DOP853", rtol: float = 1e-9,
              atol: float = 1e-12, jac=None, events: Sequence[Callable] | None = None,
              max_step: float = np.inf) -> ODERun:
    """Integrate ``dx/dt = rhs(t, x)`` from ``x(times[0]) = x0``.

    ``times`` is an increasing array of output times; the first is the initial
    time. Event functions follow ``solve_ivp`` (``g(t, x)``, optional
    ``terminal`` and ``direction`` attributes); a terminal event ends the run
    at the last output time before it, with ``stop="event"``.
    """
    x0 = np.asarray(x0, dtype=float)
    if x0.ndim != 1:
        raise ValueError("x0 must be one-dimensional")
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("times must be a strictly increasing array of length >= 2")
    if not np.all(np.isfinite(x0)):
        raise ValueError("x0 must be finite")
    extra = {} if jac is None else {"jac": jac}
    sol = _integrate.solve_ivp(rhs, (times[0], times[-1]), x0, method=method, t_eval=times,
                               rtol=rtol, atol=atol, events=events, max_step=max_step, **extra)
    if sol.status == -1:
        raise IntegrationError(f"{method} failed at t={sol.t[-1] if sol.t.size else times[0]}: {sol.message}")
    x = sol.y.T
    if not np.all(np.isfinite(x)):
        raise IntegrationError("integration produced non-finite states")
    t_events = [] if sol.t_events is None else [np.asarray(te) for te in sol.t_events]
    x_events = [] if sol.y_events is None else [np.asarray(ye) for ye in sol.y_events]
    return ODERun(t=sol.t, x=x, stop="event" if sol.status == 1 else "T",
                  t_events=t_events, x_events=x_events, nfev=int(sol.nfev), method=method)


# =========================================================================== maps
@dataclass
class MapRun:
    steps: np.ndarray             # step indices of the recorded states
    x: np.ndarray                 # (len(steps), n)

    @property
    def final(self) -> np.ndarray:
        return self.x[-1]


def iterate_map(f: Map, x0, n_steps: int, *, record_every: int = 1) -> MapRun:
    """Iterate ``x_{k+1} = f(x_k)`` for ``n_steps`` steps, recording every
    ``record_every``-th state (the initial and final states are always kept).
    Raises if the orbit leaves the finite reals."""
    if n_steps < 0 or record_every < 1:
        raise ValueError("n_steps must be >= 0 and record_every >= 1")
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1:
        raise ValueError("x0 must be one-dimensional")
    steps, rec = [0], [x.copy()]
    for k in range(1, n_steps + 1):
        x = np.asarray(f(x), dtype=float)
        if not np.all(np.isfinite(x)):
            raise IntegrationError(f"map orbit became non-finite at step {k}")
        if k % record_every == 0 or k == n_steps:
            steps.append(k)
            rec.append(x.copy())
    return MapRun(steps=np.asarray(steps), x=np.asarray(rec))


# =========================================================================== analysis
def jacobian_fd(g: Callable[[np.ndarray], np.ndarray], x, *, rel_step: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of ``g`` at ``x`` (``J[i, j] = dg_i/dx_j``)."""
    x = np.asarray(x, dtype=float)
    g0 = np.asarray(g(x), dtype=float)
    J = np.empty((g0.size, x.size))
    for j in range(x.size):
        h = rel_step * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (np.asarray(g(xp)) - np.asarray(g(xm))) / (2 * h)
    return J


@dataclass
class FixedPoint:
    x: np.ndarray
    converged: bool
    residual: float               # max |rhs(x)| (flow) or max |f(x) - x| (map)
    eigenvalues: np.ndarray       # of the Jacobian of rhs (flow) or of f (map) at x
    kind: str                     # "flow" or "map"

    def growth_rates(self) -> np.ndarray:
        """Per-mode linear growth rates: Re(lambda) for a flow,
        log|lambda| for a map (negative = contracting)."""
        if self.kind == "flow":
            return self.eigenvalues.real
        with np.errstate(divide="ignore"):
            return np.log(np.abs(self.eigenvalues))


def fixed_point(g: Callable[[np.ndarray], np.ndarray], x0, *, kind: str = "flow", jac=None,
                tol: float = 1e-10, method: str = "hybr") -> FixedPoint:
    """Find a fixed point of an autonomous flow ``dx/dt = g(x)`` (``kind="flow"``)
    or a map ``x -> g(x)`` (``kind="map"``) starting from ``x0``.

    ``jac(x)`` is the Jacobian of ``g``; a finite-difference one is used if
    omitted. ``converged`` is judged on the residual (``<= tol``), not on the
    root finder's own flag, so ``method="lm"`` can be used for fixed points
    that are not isolated (e.g. a continuous symmetry).
    """
    if kind not in ("flow", "map"):
        raise ValueError("kind must be 'flow' or 'map'")
    x0 = np.asarray(x0, dtype=float)
    J = jac if jac is not None else (lambda x: jacobian_fd(g, x))
    if kind == "flow":
        F, JF = g, J
    else:
        I = np.eye(x0.size)
        F = lambda x: np.asarray(g(x)) - x  # noqa: E731
        JF = lambda x: J(x) - I  # noqa: E731
    sol = _optimize.root(F, x0, jac=JF, method=method, tol=tol * 1e-2)
    x = sol.x
    residual = float(np.max(np.abs(F(x)))) if x.size else 0.0
    eig = np.linalg.eigvals(np.asarray(J(x), dtype=float))
    return FixedPoint(x=x, converged=residual <= tol, residual=residual, eigenvalues=eig, kind=kind)


def map_lyapunov(f: Map, jvp: Callable[[np.ndarray, np.ndarray], np.ndarray], x0, v0, n_steps: int,
                 *, n_transient: int = 0) -> float:
    """Largest Lyapunov exponent seen by the tangent vector ``v0`` along the
    orbit of ``x0`` under ``f``: ``(1/n) sum log(|J v_k| / |v_k|)``, with
    ``v`` renormalised each step. ``jvp(x, v)`` returns ``Df(x) v``.

    The first ``n_transient`` steps advance the orbit (and the tangent vector)
    without being counted. If ``v0`` lies in an invariant subspace of the
    tangent dynamics, the result is the largest exponent within that subspace.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    x = np.asarray(x0, dtype=float).copy()
    v = np.asarray(v0, dtype=float).copy()
    nv = np.linalg.norm(v)
    if nv == 0:
        raise ValueError("v0 must be non-zero")
    v /= nv
    total = 0.0
    for k in range(n_transient + n_steps):
        v = np.asarray(jvp(x, v), dtype=float)
        x = np.asarray(f(x), dtype=float)
        nv = np.linalg.norm(v)
        if not (np.isfinite(nv) and np.all(np.isfinite(x))):
            raise IntegrationError(f"orbit or tangent vector became non-finite at step {k + 1}")
        if nv == 0:
            return -np.inf
        v /= nv
        if k >= n_transient:
            total += np.log(nv)
    return total / n_steps
