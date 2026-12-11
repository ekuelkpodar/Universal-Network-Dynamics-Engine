"""Spin systems on engine E1: Ising model with Glauber dynamics (PM-051) and the Potts model (PM-177)."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import expit

from ..core.binding import implements
from ..core.model import Capability
from ..core.rng import RngLike
from ..core.state import seed_mask
from ..engines import e1_discrete as E1
from ._choice import choice_rule, gibbs_law
from .compartmental import _MarkovEpidemic


@implements("PM-051", engine="E1")
class IsingGlauber(_MarkovEpidemic):
    """Ising model under Glauber (heat-bath) dynamics.

    Standard form (Glauber, "Time-dependent statistics of the Ising model",
    J. Math. Phys. 4, 294 (1963), https://doi.org/10.1063/1.1703954). State
    ``x_i`` in {0, 1} stands for spin ``s_i = 2 x_i - 1``. Node ``i`` feels the
    local field ``H_i = J sum_j A[j, i] s_j + h`` and flips at rate
    ``w_i = (1 - s_i tanh(H_i / T)) / 2 = 1 / (1 + exp(2 s_i H_i / T))``,
    so each spin is resampled from its conditional Boltzmann law at rate 1.
    ``T = 0`` is zero-temperature dynamics: flip at rate 1 against the field,
    1/2 when ``H_i = 0``, never with it. Edge weights scale the couplings and may be negative.

    With symmetric couplings the stationary law is Boltzmann,
    ``P(s) ~ exp(-E(s) / T)`` with ``E(s) = -(J/2) sum_ij A[i, j] s_i s_j - h sum_i s_i``
    (each undirected edge counted once).

    ``method="gillespie"`` (default) is Glauber's continuous-time form;
    ``method="sequential"`` is heat-bath Monte Carlo (one sweep = one update per spin).

    Analytic:

    * ``"energy"`` - ``E(s)`` for a state ``x``.
    * ``"boltzmann"`` - the exact stationary law over all ``2^N`` states
      (``N <= 20``), indexed by ``sum_i x_i 2^i``. Needs symmetric couplings.
    * ``"ring_magnetization"`` - Glauber's exact result on the unweighted
      ring with ``h = 0``: ``E[m(t)] = m0 exp(-(1 - tanh(2J/T)) t)``, since
      ``d<s_i>/dt = -<s_i> + (gamma/2)(<s_{i-1}> + <s_{i+1}>)`` with ``gamma = tanh(2J/T)``.
    """

    compartments = ("down", "up")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, T: float, J: float = 1.0, h: float = 0.0):
        super().__init__(substrate)
        self.T, self.J, self.h = float(T), float(J), float(h)
        if not (np.isfinite(self.T) and self.T >= 0):
            raise ValueError("T must be finite and non-negative")
        if not (np.isfinite(self.J) and np.isfinite(self.h)):
            raise ValueError("J and h must be finite")
        self.params = {"T": self.T, "J": self.J, "h": self.h}

    def _flip_rate(self, s: int, c: np.ndarray) -> np.ndarray:
        H = self.J * (c[:, 1] - c[:, 0]) + self.h
        if self.T == 0:
            sh = s * H
            return np.where(sh < 0, 1.0, np.where(sh > 0, 0.0, 0.5))
        return expit(-2.0 * s * H / self.T)

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(2, (E1.Dependent(0, 1, lambda c: self._flip_rate(-1, c)),
                                     E1.Dependent(1, 0, lambda c: self._flip_rate(+1, c))))

    def initial_state(self, *, up=None, count: int | None = None, fraction: float | None = None,
                      rng: RngLike | None = None) -> np.ndarray:
        """Spins up (state 1) at ``up`` (indices or mask), a random ``count`` or ``fraction``; down elsewhere."""
        x = np.zeros(self.n, dtype=np.int64)
        x[seed_mask(self.n, seeds=up, count=count, fraction=fraction, rng=rng)] = 1
        return x

    def _can_absorb(self) -> bool:
        return False

    def _symmetric_couplings(self) -> sparse.csr_array:
        A = self.substrate.adjacency()
        if abs(A - A.T).max() > 1e-12 * max(1.0, abs(A).max()):
            raise ValueError("this result needs symmetric couplings (A = A^T)")
        return A

    def analytic(self, quantity: str, *, x=None, t=None, m0: float | None = None):
        if quantity == "energy":
            if x is None:
                raise ValueError("give x")
            s = 2.0 * np.asarray(x, dtype=float) - 1.0
            A = self._symmetric_couplings()
            return float(-0.5 * self.J * s @ (A @ s) - self.h * s.sum())
        if quantity == "boltzmann":
            N = self.n
            if N > 20:
                raise ValueError("exact enumeration is limited to N <= 20")
            if self.T == 0:
                raise ValueError("the Boltzmann law needs T > 0")
            A = self._symmetric_couplings().toarray()
            X = (np.arange(2 ** N)[:, None] >> np.arange(N)[None, :]) & 1
            S = 2.0 * X - 1.0
            E = -0.5 * self.J * np.einsum("ci,ij,cj->c", S, A, S) - self.h * S.sum(axis=1)
            w = np.exp(-(E - E.min()) / self.T)
            return w / w.sum()
        if quantity == "ring_magnetization":
            if t is None or m0 is None:
                raise ValueError("ring_magnetization needs t and m0")
            A = self._symmetric_couplings()
            if self.h != 0 or not np.all(A.data == 1) or not np.all(np.diff(A.indptr) == 2):
                raise ValueError("Glauber's closed form is for the unweighted ring (degree 2) with h = 0")
            gamma = 1.0 if self.T == 0 else np.tanh(2 * self.J / self.T)
            return m0 * np.exp(-(1 - gamma) * np.asarray(t, dtype=float))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


def _check_symmetric(A: sparse.csr_array) -> sparse.csr_array:
    if abs(A - A.T).max() > 1e-12 * max(1.0, abs(A).max()):
        raise ValueError("this result needs symmetric couplings (A = A^T)")
    return A


@implements("PM-177", engine="E1")
class Potts(_MarkovEpidemic):
    """q-state Potts model under heat-bath (Glauber) dynamics.

    Standard form (Wu, "The Potts model", Rev. Mod. Phys. 54, 235 (1982),
    https://doi.org/10.1103/revmodphys.54.235): states ``0 .. q-1``, energy
    ``E(x) = -(J/2) sum_ij A[i, j] [x_i = x_j]`` (each undirected edge once).
    Each node, at rate 1 (``method="gillespie"``, default) or once per sweep
    (``method="sequential"``), resamples its state from its conditional
    Boltzmann law ``P(b) ~ exp(J C[i, b] / T)``, with ``C[i, b] = sum_j A[j, i] [x_j = b]``.
    ``T = 0`` picks uniformly among the most common neighbour states.
    ``q = 2`` is the Ising model (PM-051) with coupling ``J/2``.

    With symmetric couplings the stationary law is Boltzmann.

    Analytic: ``"energy"`` of a state ``x``; ``"boltzmann"`` - exact law over
    all ``q^N`` states (at most ``2^20``), indexed by ``sum_i x_i q^i``.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, q: int, T: float, J: float = 1.0):
        super().__init__(substrate)
        if int(q) != q or q < 2:
            raise ValueError("q must be an integer >= 2")
        self.q, self.T, self.J = int(q), float(T), float(J)
        if not (np.isfinite(self.T) and self.T >= 0) or not np.isfinite(self.J):
            raise ValueError("T must be finite and non-negative, J finite")
        self.compartments = tuple(f"state{k}" for k in range(self.q))
        self.params = {"q": self.q, "T": self.T, "J": self.J}

    def rule(self) -> E1.TransitionRule:
        J = self.J
        return choice_rule(self.q, lambda c: J * c, np.inf if self.T == 0 else 1.0 / self.T)

    def initial_state(self, *, values=None, rng: RngLike | None = None) -> np.ndarray:
        """Given ``values``, or uniformly random states (needs ``rng``)."""
        if values is not None:
            x = np.asarray(values, dtype=np.int64)
            if x.shape != (self.n,) or x.min() < 0 or x.max() >= self.q:
                raise ValueError(f"values must be {self.n} states in 0..{self.q - 1}")
            return x.copy()
        if rng is None:
            raise ValueError("give values or rng")
        from ..core.rng import as_generator
        return as_generator(rng).integers(0, self.q, self.n)

    def _can_absorb(self) -> bool:
        return False

    def _energies(self, X: np.ndarray) -> np.ndarray:
        A = sparse.coo_array(sparse.triu(_check_symmetric(self.substrate.adjacency()), k=1))
        if self.substrate.adjacency().diagonal().any():
            raise ValueError("self-loops are not supported in the energy")
        return -self.J * ((X[:, A.row] == X[:, A.col]) * A.data).sum(axis=1)

    def analytic(self, quantity: str, *, x=None):
        if quantity == "energy":
            if x is None:
                raise ValueError("give x")
            return float(self._energies(np.asarray(x)[None, :])[0])
        if quantity == "boltzmann":
            if self.T == 0:
                raise ValueError("the Boltzmann law needs T > 0")
            return gibbs_law(self.n, self.q, lambda X: -self._energies(X) / self.T)
        raise ValueError(f"unknown analytic quantity {quantity!r}")
