"""Games on networks, engine E1: logit response dynamics (PM-114)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..core.binding import implements
from ..core.model import Capability
from ..core.rng import RngLike, as_generator
from ..engines import e1_discrete as E1
from ._choice import choice_rule, gibbs_law
from .compartmental import _MarkovEpidemic


@implements("PM-114", engine="E1")
class LogitResponse(_MarkovEpidemic):
    """Logit response (log-linear learning) in a network game.

    Standard form (Blume, "The statistical mechanics of strategic
    interaction", Games Econ. Behav. 5, 387 (1993),
    https://doi.org/10.1006/game.1993.1023). Each node plays one of ``n``
    strategies against all its in-neighbours. ``payoffs[a, b]`` is what a
    player using ``a`` earns against one using ``b``, scaled by the edge
    weight: ``pi_i(a) = sum_j A[j, i] payoffs[a, x_j]``. A revising node
    picks ``a`` with probability ``~ exp(beta pi_i(a))``; ``beta = inf`` is
    best response with uniform tie-breaking.

    The workbook gives discrete time: the default ``method="sequential"``
    revises every node once per sweep (random order). ``method="gillespie"``
    revises each node at rate 1 (Blume's asynchronous clocks).

    On an undirected graph a symmetric two-player game with
    ``payoffs[a, b] = V[a, b] + c[b]`` (``V`` symmetric) is a potential game:
    the stationary law is ``P(x) ~ exp(beta Phi(x))`` with
    ``Phi(x) = sum_{i<j} A[i, j] V[x_i, x_j]`` (Blume 1993). Every 2x2 game
    has this form.

    Analytic: ``"potential"`` - the matrix ``V`` (raises if the game is not a
    potential game); ``"stationary"`` - the exact Gibbs law over all ``n^N``
    states, indexed by ``sum_i x_i n^i``.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    default_method = "sequential"

    def __init__(self, substrate, *, payoffs, beta: float):
        super().__init__(substrate)
        U = np.asarray(payoffs, dtype=float)
        if U.ndim != 2 or U.shape[0] != U.shape[1] or U.shape[0] < 2 or not np.all(np.isfinite(U)):
            raise ValueError("payoffs must be a finite square matrix with at least two strategies")
        if not (beta >= 0):
            raise ValueError("beta must be non-negative (inf allowed)")
        self.U, self.beta = U, float(beta)
        self.n_strategies = U.shape[0]
        self.compartments = tuple(f"strategy{k}" for k in range(self.n_strategies))
        self.params = {"payoffs": U, "beta": self.beta}

    def rule(self) -> E1.TransitionRule:
        U = self.U
        return choice_rule(self.n_strategies, lambda c: c @ U.T, self.beta)

    def initial_state(self, *, values=None, rng: RngLike | None = None) -> np.ndarray:
        """Given ``values``, or uniformly random strategies (needs ``rng``)."""
        if values is not None:
            x = np.asarray(values, dtype=np.int64)
            if x.shape != (self.n,) or x.min() < 0 or x.max() >= self.n_strategies:
                raise ValueError(f"values must be {self.n} strategies in 0..{self.n_strategies - 1}")
            return x.copy()
        if rng is None:
            raise ValueError("give values or rng")
        return as_generator(rng).integers(0, self.n_strategies, self.n)

    def _can_absorb(self) -> bool:
        return np.isinf(self.beta)

    def potential(self) -> np.ndarray:
        U = self.U
        c = U[0, :] - U[:, 0]  # c[b] - c[0] = U[0, b] - U[b, 0], with c[0] = 0
        V = U - c[None, :]
        if not np.allclose(V, V.T, rtol=0, atol=1e-12 * max(1.0, np.abs(U).max())):
            raise ValueError("these payoffs do not define a potential game")
        return V

    def analytic(self, quantity: str):
        if quantity == "potential":
            return self.potential()
        if quantity == "stationary":
            if np.isinf(self.beta):
                raise ValueError("the Gibbs law needs a finite beta")
            V = self.potential()
            A = self.substrate.adjacency()
            if self.substrate.directed or abs(A - A.T).max() > 0:
                raise ValueError("the Gibbs law needs an undirected graph")
            if A.diagonal().any():
                raise ValueError("self-loops are not supported")
            T = sparse.coo_array(sparse.triu(A, k=1))
            beta = self.beta
            return gibbs_law(self.n, self.n_strategies,
                             lambda X: beta * (V[X[:, T.row], X[:, T.col]] * T.data).sum(axis=1))
        raise ValueError(f"unknown analytic quantity {quantity!r}")
