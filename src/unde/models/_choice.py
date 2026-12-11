"""Shared E1 rule: logit (heat-bath) choice among ``n`` states.

An updated node picks state ``b`` with probability proportional to
``exp(beta * u_b)``, where the utilities ``u`` are a function of its
neighbour counts. As E1 transitions, ``a -> b`` (``b != a``) has rate equal to
that probability: with Gillespie each node revises at rate 1; with
sequential sweeps, once per sweep. ``beta = inf`` picks uniformly among the
best states.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..engines import e1_discrete as E1


def choice_probabilities(u: np.ndarray, beta: float) -> np.ndarray:
    """Row-wise logit probabilities of utilities ``u`` (shape ``(m, n)``)."""
    u = np.asarray(u, dtype=float)
    mx = u.max(axis=1, keepdims=True)
    if np.isinf(beta):
        best = (mx - u) <= 1e-12 * np.maximum(1.0, np.abs(mx))
        return best / best.sum(axis=1, keepdims=True)
    e = np.exp(beta * (u - mx))
    return e / e.sum(axis=1, keepdims=True)


def choice_rule(n: int, utilities: Callable[[np.ndarray], np.ndarray], beta: float,
                normalize: bool = False) -> E1.TransitionRule:
    """E1 rule for logit choice; ``utilities(c)`` maps count rows ``(m, n)`` to utilities ``(m, n)``."""
    if n < 2:
        raise ValueError("need at least two states")

    def column(b):
        return lambda c: choice_probabilities(utilities(c), beta)[:, b]

    return E1.TransitionRule(n, tuple(E1.Dependent(a, b, column(b)) for a in range(n) for b in range(n) if a != b),
                             normalize=normalize)


def gibbs_law(N: int, n: int, log_weight: Callable[[np.ndarray], np.ndarray], max_states: int = 2 ** 20):
    """Exact law over all ``n^N`` configurations (index ``sum_i x_i n^i``) with
    unnormalised log-weights ``log_weight(X)`` for the ``(n^N, N)`` array ``X``."""
    if n ** N > max_states:
        raise ValueError(f"exact enumeration is limited to {max_states} configurations")
    X = (np.arange(n ** N)[:, None] // n ** np.arange(N)[None, :]) % n
    lw = log_weight(X)
    w = np.exp(lw - lw.max())
    return w / w.sum()
