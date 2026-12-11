"""E1 Discrete-state update.

Node states are integers ``0 .. n_states-1``. The engine keeps, for every node
``i`` and state ``k``, the weighted count of in-neighbours in state ``k``::

    C[i, k] = sum_j A[j, i] * [x_j == k]

(influence travels along edges ``j -> i``), updates it incrementally, and
offers three update schemes:

* :func:`gillespie` - exact continuous-time stochastic simulation (direct
  method) for a :class:`TransitionRule`: a set of spontaneous transitions
  ``a -> b`` at a constant rate, neighbour-induced transitions
  ``a -> b`` at ``rate * C[i, inducer]``, and count-dependent transitions
  ``a -> b`` at any rate ``f(C[i, :])`` (all optionally using ``C`` divided by
  the node's weighted in-degree, for "fraction of neighbours" rules).
* :func:`synchronous` - discrete steps; every node updates simultaneously from
  the previous state.
* :func:`asynchronous` - discrete steps; each step is one sweep that updates
  nodes one at a time in a fresh random order, each seeing the current state.

The stepped schemes take any :class:`NodeUpdateRule`. A
:class:`TransitionRule` becomes one via :meth:`TransitionRule.discretize`:
in a step of length ``dt`` a node with total hazard ``h`` changes state with
probability ``1 - exp(-h dt)``, choosing the transition in proportion to its
hazard. This is the standard exponential discretisation; it tends to the
Gillespie process as ``dt -> 0``. :meth:`TransitionRule.sequential` instead
reads the hazards as per-update probabilities (they must sum to at most 1):
with :func:`asynchronous` this is random-sequential Monte Carlo, e.g.
heat-bath Glauber dynamics, with one sweep = one Monte Carlo step per node.

No model-specific logic lives here: models supply the rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from ..core.rng import RngLike, as_generator
from ..substrates.base import Substrate

# --------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class Spontaneous:
    """``source -> target`` at constant ``rate``."""

    source: int
    target: int
    rate: float


@dataclass(frozen=True)
class Induced:
    """``source -> target`` at ``rate * C[i, inducer]`` (weighted in-neighbours in ``inducer``)."""

    source: int
    target: int
    inducer: int
    rate: float


@dataclass(frozen=True)
class Dependent:
    """``source -> target`` at rate ``rate_fn(c)``, any function of the neighbour counts.

    ``rate_fn`` takes an ``(m, n_states)`` array of rows ``C[i, :]`` (divided
    by the weighted in-degree if the rule normalises) and returns ``m``
    non-negative finite rates. It must depend on nothing else, so that a node's
    rate only changes when it or an in-neighbour changes state.
    """

    source: int
    target: int
    rate_fn: Callable[[np.ndarray], np.ndarray]


@runtime_checkable
class NodeUpdateRule(Protocol):
    """A rule for the stepped schemes."""

    n_states: int

    def update(self, idx: np.ndarray, x: np.ndarray, C: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """New states for nodes ``idx`` given current states ``x`` (all nodes)
        and neighbour counts ``C[idx]``. Must not modify ``x`` or ``C``."""
        ...


@dataclass(frozen=True)
class TransitionRule:
    """Markovian transitions: spontaneous, linear in neighbour counts, or any
    function of them.

    If ``normalize`` is true, induced and dependent rates use ``C[i, k] / s_i``
    where ``s_i`` is node ``i``'s weighted in-degree (nodes with ``s_i = 0``
    see all-zero counts, so their induced rates are zero).
    """

    n_states: int
    transitions: tuple[Spontaneous | Induced | Dependent, ...]
    normalize: bool = False
    _src: np.ndarray = field(init=False, repr=False, compare=False)
    _dst: np.ndarray = field(init=False, repr=False, compare=False)
    _ind: np.ndarray = field(init=False, repr=False, compare=False)
    _rate: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.n_states < 1:
            raise ValueError("n_states must be >= 1")
        if not self.transitions:
            raise ValueError("a TransitionRule needs at least one transition")
        for t in self.transitions:
            states = [t.source, t.target] + ([t.inducer] if isinstance(t, Induced) else [])
            if any(not (0 <= s < self.n_states) for s in states):
                raise ValueError(f"{t} refers to a state outside 0..{self.n_states - 1}")
            if t.source == t.target:
                raise ValueError(f"{t} does not change state")
            if isinstance(t, Dependent):
                if not callable(t.rate_fn):
                    raise ValueError(f"{t} needs a callable rate_fn")
                continue
            if not (np.isfinite(t.rate) and t.rate >= 0):
                raise ValueError(f"{t} has an invalid rate")
        object.__setattr__(self, "_src", np.array([t.source for t in self.transitions]))
        object.__setattr__(self, "_dst", np.array([t.target for t in self.transitions]))
        object.__setattr__(self, "_ind", np.array(
            [t.inducer if isinstance(t, Induced) else (-2 if isinstance(t, Dependent) else -1)
             for t in self.transitions]))
        object.__setattr__(self, "_rate", np.array(
            [np.nan if isinstance(t, Dependent) else float(t.rate) for t in self.transitions]))

    def hazards(self, idx: np.ndarray, x: np.ndarray, C: np.ndarray, inv_strength: np.ndarray | None) -> np.ndarray:
        """``(len(idx), n_transitions)`` hazards of each transition at each node."""
        s = x[idx]
        H = np.zeros((len(idx), len(self.transitions)))
        for k in range(len(self.transitions)):
            on = s == self._src[k]
            if not on.any():
                continue
            if self._ind[k] == -1:
                H[on, k] = self._rate[k]
            elif self._ind[k] == -2:
                c = C[idx[on]]
                if inv_strength is not None:
                    c = c * inv_strength[idx[on], None]
                h = np.asarray(self.transitions[k].rate_fn(c), dtype=float)
                if h.shape != (int(on.sum()),) or not np.all(np.isfinite(h)) or np.any(h < 0):
                    raise ValueError(f"rate_fn of {self.transitions[k]} must return "
                                     "one finite non-negative rate per row")
                H[on, k] = h
            else:
                c = C[idx[on], self._ind[k]]
                if inv_strength is not None:
                    c = c * inv_strength[idx[on]]
                H[on, k] = self._rate[k] * np.maximum(c, 0.0)  # clip float drift
        return H

    def discretize(self, dt: float) -> "DiscretizedTransitions":
        return DiscretizedTransitions(self, dt)

    def sequential(self) -> "SequentialTransitions":
        """The hazards read as per-update probabilities (see :class:`SequentialTransitions`)."""
        return SequentialTransitions(self)


def _pick(H: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each row of non-negative weights (positive sum), a column with probability proportional to it."""
    cum = np.cumsum(H, axis=1)
    v = rng.random(H.shape[0]) * cum[:, -1]
    return np.minimum((cum <= v[:, None]).sum(axis=1), H.shape[1] - 1)


@dataclass(frozen=True)
class DiscretizedTransitions:
    """A :class:`TransitionRule` as a stepped :class:`NodeUpdateRule` with step ``dt``."""

    rule: TransitionRule
    dt: float
    inv_strength: np.ndarray | None = None

    def __post_init__(self):
        if not (self.dt > 0 and np.isfinite(self.dt)):
            raise ValueError("dt must be positive and finite")

    @property
    def n_states(self) -> int:
        return self.rule.n_states

    def update(self, idx, x, C, rng):
        H = self.rule.hazards(idx, x, C, self.inv_strength)
        h = H.sum(axis=1)
        new = x[idx].copy()
        u = rng.random(len(idx))
        moves = u < -np.expm1(-h * self.dt)
        if moves.any():
            new[moves] = self.rule._dst[_pick(H[moves], rng)]
        return new


@dataclass(frozen=True)
class SequentialTransitions:
    """A :class:`TransitionRule` whose hazards are per-update probabilities.

    An updated node takes transition ``k`` with probability ``H[k]`` and stays
    put with probability ``1 - sum_k H[k]``; the hazards must sum to at most 1.
    With :func:`asynchronous` this is random-sequential Monte Carlo (one
    sweep = one attempted update per node), the usual discrete-time form of
    heat-bath Glauber, q-voter and majority-vote dynamics. Its continuous-time
    counterpart, each node updating at rate 1, is :func:`gillespie` on the
    same rule.
    """

    rule: TransitionRule
    inv_strength: np.ndarray | None = None

    @property
    def n_states(self) -> int:
        return self.rule.n_states

    def update(self, idx, x, C, rng):
        H = self.rule.hazards(idx, x, C, self.inv_strength)
        h = H.sum(axis=1)
        if np.any(h > 1 + 1e-12):
            raise ValueError("sequential transitions need hazards summing to at most 1 at every node")
        new = x[idx].copy()
        moves = rng.random(len(idx)) < h
        if moves.any():
            new[moves] = self.rule._dst[_pick(H[moves], rng)]
        return new


# --------------------------------------------------------------------------- runs


@dataclass
class E1Run:
    """Raw engine output. ``counts[t, k]`` = nodes in state ``k`` at ``times[t]``."""

    times: np.ndarray
    counts: np.ndarray
    final_state: np.ndarray
    states: np.ndarray | None
    n_events: int
    stop_reason: str


def _check_state(sub: Substrate, x0, n_states: int) -> np.ndarray:
    x = np.asarray(x0)
    if x.shape != (sub.n_nodes,):
        raise ValueError(f"state must have shape ({sub.n_nodes},), got {x.shape}")
    if not np.issubdtype(x.dtype, np.integer):
        if not np.all(np.equal(np.mod(x, 1), 0)):
            raise ValueError("E1 states must be integers")
    x = x.astype(np.int64, copy=True)
    if x.min(initial=0) < 0 or x.max(initial=0) >= n_states:
        raise ValueError(f"states must lie in 0..{n_states - 1}")
    return x


def neighbour_counts(sub: Substrate, x: np.ndarray, n_states: int, t: float | None = None) -> np.ndarray:
    """``C[i, k] = sum_j A[j, i] [x_j == k]`` as a dense ``(n, n_states)`` array."""
    onehot = np.zeros((sub.n_nodes, n_states))
    onehot[np.arange(sub.n_nodes), x] = 1.0
    return np.asarray(sub.adjacency_transpose(t) @ onehot)


def _arc_counts(sub: Substrate, x: np.ndarray, n_states: int) -> np.ndarray:
    """Integer ``N[i, k]`` = number of in-arcs of ``i`` from nodes in state ``k``."""
    AT = sub.adjacency_transpose()
    ones = AT.copy()
    ones.data = np.ones_like(ones.data)
    onehot = np.zeros((sub.n_nodes, n_states), dtype=np.int64)
    onehot[np.arange(sub.n_nodes), x] = 1
    return np.asarray(ones @ onehot).astype(np.int64)


def _move(C: np.ndarray, Nc: np.ndarray, nb: np.ndarray, w: np.ndarray, a: int, b: int) -> None:
    """Node with out-arcs to ``nb`` (weights ``w``) moves from state ``a`` to ``b``.

    Incremental float updates of the weighted sums ``C`` leave rounding
    residues (e.g. ``0.3 + 0.2 - 0.3 - 0.2 != 0``); a residue where the true
    sum is zero would give a spurious positive rate. The integer counts
    ``Nc`` say exactly when no in-neighbour is left in a state, and the
    weighted sum is then reset to exactly 0. CSR indices within a row are
    unique, so the fancy-index updates are safe.
    """
    C[nb, a] -= w
    C[nb, b] += w
    Nc[nb, a] -= 1
    Nc[nb, b] += 1
    empty = nb[Nc[nb, a] == 0]
    C[empty, a] = 0.0


def _inv_strength(sub: Substrate, normalize: bool) -> np.ndarray | None:
    if not normalize:
        return None
    s = sub.in_degree(weighted=True)
    inv = np.zeros_like(s, dtype=float)
    inv[s > 0] = 1.0 / s[s > 0]
    return inv


def gillespie(
    sub: Substrate,
    rule: TransitionRule,
    x0,
    *,
    rng: RngLike,
    t_max: float = np.inf,
    max_events: int = 10_000_000,
    t_eval: np.ndarray | None = None,
) -> E1Run:
    """Exact stochastic simulation (Gillespie direct method).

    Records the state counts after every event. If ``t_eval`` is given, also
    returns full state snapshots ``states[m]`` = state at time ``t_eval[m]``.
    Stops when the total rate is zero ("absorbing"), when the next event would
    fall after ``t_max`` ("t_max"), or after ``max_events`` ("max_events").
    """
    gen = as_generator(rng)
    K = rule.n_states
    x = _check_state(sub, x0, K)
    n = sub.n_nodes
    A = sub.adjacency()
    C = neighbour_counts(sub, x, K)
    Nc = _arc_counts(sub, x, K)
    inv_s = _inv_strength(sub, rule.normalize)
    all_idx = np.arange(n)
    H = rule.hazards(all_idx, x, C, inv_s)
    r = H.sum(axis=1)

    counts = np.bincount(x, minlength=K)
    times, rec = [0.0], [counts.copy()]
    if t_eval is not None:
        t_eval = np.asarray(t_eval, dtype=float)
        if np.any(np.diff(t_eval) < 0) or (t_eval.size and t_eval[0] < 0):
            raise ValueError("t_eval must be non-decreasing and non-negative")
        snaps = np.empty((len(t_eval), n), dtype=np.int64)
        m = 0
    t = 0.0
    n_events = 0
    reason = "max_events"
    while n_events < max_events:
        cs = np.cumsum(r)
        R = cs[-1]
        if not R > 0:
            reason = "absorbing"
            break
        t_next = t + gen.exponential(1.0 / R)
        if t_eval is not None:
            while m < len(t_eval) and t_eval[m] < t_next and t_eval[m] <= t_max:
                snaps[m] = x
                m += 1
        if t_next > t_max:
            reason = "t_max"
            break
        t = t_next
        i = int(np.searchsorted(cs, gen.random() * R, side="right"))
        i = min(i, n - 1)
        while r[i] <= 0:  # guard against landing on a zero-rate node at a float boundary
            i -= 1
        hi = rule.hazards(np.array([i]), x, C, inv_s)[0]
        ch = np.cumsum(hi)
        k = min(int(np.searchsorted(ch, gen.random() * ch[-1], side="right")), len(ch) - 1)
        a, b = x[i], rule._dst[k]
        x[i] = b
        lo, hi_ = A.indptr[i], A.indptr[i + 1]
        nb, w = A.indices[lo:hi_], A.data[lo:hi_]
        _move(C, Nc, nb, w, a, b)
        touched = np.append(nb, i)  # duplicates (self-loop) just write the same rate twice
        r[touched] = rule.hazards(touched, x, C, inv_s).sum(axis=1)
        counts[a] -= 1
        counts[b] += 1
        times.append(t)
        rec.append(counts.copy())
        n_events += 1
    if t_eval is not None and m < len(t_eval):
        if reason != "absorbing":
            raise ValueError(f"run stopped ({reason}) at t={t:.6g} before t_eval[-1]={t_eval[-1]:.6g}")
        snaps[m:] = x  # absorbing: the state no longer changes
    return E1Run(
        times=np.asarray(times), counts=np.asarray(rec), final_state=x,
        states=snaps if t_eval is not None else None, n_events=n_events, stop_reason=reason,
    )


def _stepped(sub, rule, x0, rng, n_steps, dt, record_states, until_fixed_point, sweep):
    gen = as_generator(rng)
    K = rule.n_states
    x = _check_state(sub, x0, K)
    if isinstance(rule, TransitionRule):
        raise TypeError("pass rule.discretize(dt) (or another NodeUpdateRule) to stepped schemes")
    rule_dt = getattr(rule, "dt", None)
    if dt is None:
        dt = 1.0 if rule_dt is None else float(rule_dt)
    elif rule_dt is not None and not np.isclose(dt, rule_dt):
        raise ValueError(f"dt={dt} disagrees with the rule's step dt={rule_dt}")
    if isinstance(rule, DiscretizedTransitions) and rule.rule.normalize and rule.inv_strength is None:
        rule = DiscretizedTransitions(rule.rule, rule.dt, _inv_strength(sub, True))
    if isinstance(rule, SequentialTransitions) and rule.rule.normalize and rule.inv_strength is None:
        rule = SequentialTransitions(rule.rule, _inv_strength(sub, True))
    n = sub.n_nodes
    C = neighbour_counts(sub, x, K)
    Nc = _arc_counts(sub, x, K)
    counts = [np.bincount(x, minlength=K)]
    snaps = [x.copy()] if record_states else None
    reason = "n_steps"
    changes = 0
    for step in range(n_steps):
        x_before = x.copy()
        x, C, Nc = sweep(sub, rule, x, C, Nc, gen)
        changes += int((x != x_before).sum())
        counts.append(np.bincount(x, minlength=K))
        if record_states:
            snaps.append(x.copy())
        if until_fixed_point and np.array_equal(x, x_before):
            reason = "fixed_point"
            break
    T = len(counts)
    return E1Run(
        times=np.arange(T) * dt, counts=np.asarray(counts), final_state=x,
        states=np.asarray(snaps) if record_states else None, n_events=changes, stop_reason=reason,
    )


def _sync_sweep(sub, rule, x, C, Nc, gen):
    idx = np.arange(sub.n_nodes)
    new = np.asarray(rule.update(idx, x, C, gen), dtype=np.int64)
    if new.shape != x.shape:
        raise ValueError("rule.update returned the wrong shape")
    if (new != x).any():
        x = new
        C = neighbour_counts(sub, x, rule.n_states)  # recomputed exactly: no residues
        Nc = _arc_counts(sub, x, rule.n_states)
    return x, C, Nc


def _async_sweep(sub, rule, x, C, Nc, gen):
    A = sub.adjacency()
    for i in gen.permutation(sub.n_nodes):
        b = int(rule.update(np.array([i]), x, C, gen)[0])
        a = x[i]
        if b != a:
            x[i] = b
            lo, hi = A.indptr[i], A.indptr[i + 1]
            _move(C, Nc, A.indices[lo:hi], A.data[lo:hi], a, b)
    return x, C, Nc


def synchronous(sub: Substrate, rule: NodeUpdateRule, x0, *, rng: RngLike, n_steps: int,
                dt: float | None = None, record_states: bool = False, until_fixed_point: bool = False) -> E1Run:
    """All nodes update at once from the previous state, ``n_steps`` times.

    ``dt`` is the time per step; it defaults to the rule's own ``dt`` (for a
    discretised TransitionRule) or 1, and must agree with the rule's if both exist.

    ``until_fixed_point`` stops early after a step that changes nothing; this is
    only meaningful for deterministic rules.
    """
    return _stepped(sub, rule, x0, rng, n_steps, dt, record_states, until_fixed_point, _sync_sweep)


def asynchronous(sub: Substrate, rule: NodeUpdateRule, x0, *, rng: RngLike, n_steps: int,
                 dt: float | None = None, record_states: bool = False, until_fixed_point: bool = False) -> E1Run:
    """Random-sequential updates: each step is one sweep over all nodes in a
    fresh random order, each node seeing the current (partly updated) state."""
    return _stepped(sub, rule, x0, rng, n_steps, dt, record_states, until_fixed_point, _async_sweep)


def sample_counts(times: np.ndarray, counts: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Piecewise-constant (right-continuous) value of an event trajectory on ``grid``."""
    pos = np.searchsorted(times, grid, side="right") - 1
    return counts[np.clip(pos, 0, len(times) - 1)]


def birth_death_stationary(up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Stationary distribution of a birth-death chain on ``0 .. K``.

    ``up[k]`` is the rate ``k -> k+1`` (``k = 0 .. K-1``) and ``down[k]`` the
    rate ``k+1 -> k``. By detailed balance ``pi[k+1] / pi[k] = up[k] / down[k]``;
    computed in log space. All rates must be positive (an irreducible chain).
    """
    up, down = np.asarray(up, dtype=float), np.asarray(down, dtype=float)
    if up.shape != down.shape or up.ndim != 1:
        raise ValueError("up and down must be 1-d arrays of equal length")
    if np.any(up <= 0) or np.any(down <= 0) or not (np.all(np.isfinite(up)) and np.all(np.isfinite(down))):
        raise ValueError("birth-death rates must be positive and finite")
    logp = np.concatenate([[0.0], np.cumsum(np.log(up) - np.log(down))])
    p = np.exp(logp - logp.max())
    return p / p.sum()


def time_average_counts(times: np.ndarray, counts: np.ndarray, t_start: float, t_end: float,
                        n_values: int) -> np.ndarray:
    """Fraction of ``[t_start, t_end]`` an integer event trajectory spends at each value ``0 .. n_values-1``."""
    times = np.asarray(times, dtype=float)
    if not (t_end > t_start):
        raise ValueError("need t_end > t_start")
    edges = np.clip(np.append(times, np.inf), t_start, t_end)
    dur = np.diff(edges)
    return np.bincount(np.asarray(counts), weights=dur, minlength=n_values)[:n_values] / (t_end - t_start)


def birth_death_exit_probability(up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Probability of absorption at ``K`` (rather than 0) from each state ``0 .. K``
    of a birth-death chain absorbed at both ends.

    ``up[k-1]`` and ``down[k-1]`` are the rates ``k -> k+1`` and ``k -> k-1``
    at the interior states ``k = 1 .. K-1`` (all positive). The classical
    solution is ``P_k = sum_{j<k} rho_j / sum_{j<K} rho_j`` with
    ``rho_j = prod_{i<=j} down_i / up_i``.
    """
    up, down = np.asarray(up, dtype=float), np.asarray(down, dtype=float)
    if up.shape != down.shape or up.ndim != 1:
        raise ValueError("up and down must be 1-d arrays of equal length")
    if np.any(up <= 0) or np.any(down <= 0) or not (np.all(np.isfinite(up)) and np.all(np.isfinite(down))):
        raise ValueError("interior birth-death rates must be positive and finite")
    logrho = np.concatenate([[0.0], np.cumsum(np.log(down) - np.log(up))])
    rho = np.exp(logrho - logrho.max())
    return np.concatenate([[0.0], np.cumsum(rho)]) / rho.sum()
