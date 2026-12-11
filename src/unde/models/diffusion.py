"""Continuous-time transport on engine E3: insulated heat diffusion (PM-147),
advection-diffusion (PM-034), fractional diffusion (PM-033) and the
continuous-time quantum walk (PM-148)."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..engines import e3_linear as E3
from ..substrates.operators import laplacian


def _values(v, n: int, what: str, dtype=float) -> np.ndarray:
    x = np.asarray(v, dtype=dtype)
    if x.shape != (n,):
        raise ValueError(f"{what} must have length {n}")
    return x.copy()


def _point_or_values(n, values, node, mass=1.0):
    if (values is None) == (node is None):
        raise ValueError("give exactly one of values, node")
    if values is not None:
        return _values(values, n, "values")
    x = np.zeros(n)
    x[node] = mass
    return x


def _undirected(sub, who: str) -> sparse.csr_array:
    A = sub.adjacency()
    if sub.directed or abs(A - A.T).max() > 0:
        raise ValueError(f"{who} needs an undirected graph")
    if sub.has_negative_weights():
        raise ValueError(f"{who} needs non-negative weights")
    return A


def _affine_solution(G: sparse.csr_array, b: np.ndarray, x0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """``x' = G x + b`` exactly, via the augmented linear system ``[x; 1]``."""
    n = G.shape[0]
    Gaug = sparse.bmat([[G, sparse.csr_array(b.reshape(n, 1))], [None, sparse.csr_array((1, 1))]], format="csr")
    return E3.propagate(Gaug, np.append(x0, 1.0), times)[:, :n]


# =========================================================================== PM-147
@implements("PM-147", engine="E3")
class InsulatedHeatDiffusion(Model):
    """Insulated heat diffusion (diffusion with a uniform leak).

    Standard form (Vandin, Upfal & Raphael, "Algorithms for detecting
    significantly mutated pathways in cancer", J. Comput. Biol. 18, 507
    (2011), https://doi.org/10.1089/cmb.2010.0265, the HotNet influence
    measure)::

        dx/dt = -(L + gamma I) x + b

    with the diffusion Laplacian ``L`` (as PM-031: heat flows along
    ``i -> j`` at rate ``A[i, j] x_i``), leak rate ``gamma > 0`` at every node,
    and heat sources ``b``. With a constant source the heat settles at
    ``x* = (L + gamma I)^{-1} b``.

    The influence matrix ``F = gamma (L + gamma I)^{-1}`` has columns summing
    to 1: ``F[j, s]`` is the probability that a continuous-time walker
    released at ``s`` (jumping along arcs at rate ``A``) is absorbed at ``j``
    when it is killed at rate ``gamma``, i.e. the share of heat injected at
    ``s`` that leaks out at ``j``.

    ``simulate(state0, times=, sources=)`` solves the ODE exactly (E3, augmented
    system). Analytic: ``"equilibrium"`` (needs ``sources``), ``"influence"`` (dense ``F``).
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, gamma: float):
        super().__init__(substrate)
        if substrate.has_negative_weights():
            raise ValueError("heat diffusion needs non-negative weights")
        if not (np.isfinite(gamma) and gamma > 0):
            raise ValueError("gamma must be positive and finite")
        self.gamma = float(gamma)
        self.L = laplacian(substrate)
        self.M = sparse.csr_array(self.L + self.gamma * sparse.identity(self.n))
        self.params = {"gamma": self.gamma}

    def initial_state(self, *, values=None, node: int | None = None, mass: float = 1.0) -> np.ndarray:
        if values is None and node is None:
            return np.zeros(self.n)
        return _point_or_values(self.n, values, node, mass)

    def simulate(self, state0, *, times, sources=None) -> Result:
        times = np.atleast_1d(np.asarray(times, dtype=float))
        b = np.zeros(self.n) if sources is None else _values(sources, self.n, "sources")
        X = _affine_solution(sparse.csr_array(-self.M), b, _values(state0, self.n, "state0"), times)
        return Result(final_state=X[np.argmax(times)], times=times, states=X,
                      trajectory={"total": X.sum(axis=1)}, meta={"params": self.params})

    def analytic(self, quantity: str, *, sources=None):
        if quantity == "equilibrium":
            if sources is None:
                raise ValueError("equilibrium needs sources")
            # (L + gamma I) x = b  <=>  (I + L / gamma) x = b / gamma
            return E3.solve(self.L, _values(sources, self.n, "sources") / self.gamma, alpha=-1.0 / self.gamma)
        if quantity == "influence":
            if self.n > 3000:
                raise ValueError("the dense influence matrix is limited to N <= 3000")
            return self.gamma * np.linalg.inv(self.M.toarray())
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== PM-034
@implements("PM-034", engine="E3")
class AdvectionDiffusion(Model):
    """Advection-diffusion on a graph.

    Standard form (Chapman & Mesbahi, "Advection on graphs", IEEE CDC 2011,
    https://doi.org/10.1109/cdc.2011.6161471): a directed flow carries
    quantity along arc ``i -> j`` at rate ``F[i, j] x_i`` (the substrate's
    weights are the flow ``F``), and diffusion with coefficient ``D`` mixes it
    symmetrically along every edge of the underlying undirected graph (unit
    weight per edge)::

        dx/dt = -(L_adv + D L_sym) x,  L_adv = diag(out-flow) - F^T

    Mass is conserved. ``D = 0`` is pure advection, which is the diffusion
    form of Laplacian diffusion (PM-031) with weights ``F``. If the flow is
    divergence-free (in-flow equals out-flow at every node) the uniform state
    is stationary for every ``D``.

    ``simulate(state0, times=)`` is exact (``expm_multiply`` on E3).
    Analytic: ``"stationary"`` - the conserved limit ``sum(x0) * pi`` with
    ``pi`` spanning the kernel (strongly connected flow-plus-diffusion graph).
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, D: float = 0.0):
        super().__init__(substrate)
        if substrate.has_negative_weights():
            raise ValueError("flow weights must be non-negative")
        if not (np.isfinite(D) and D >= 0):
            raise ValueError("D must be finite and non-negative")
        F = substrate.adjacency()
        support = sparse.csr_array(((F + F.T) != 0).astype(float))
        support.setdiag(0)
        support.eliminate_zeros()
        self.D = float(D)
        self.L_adv = laplacian(F)  # diffusion convention: D_out - F^T
        self.L_sym = laplacian(support)
        self.params = {"D": self.D}

    def generator(self) -> sparse.csr_array:
        return sparse.csr_array(-(self.L_adv + self.D * self.L_sym))

    def initial_state(self, *, values=None, node: int | None = None, mass: float = 1.0) -> np.ndarray:
        return _point_or_values(self.n, values, node, mass)

    def simulate(self, state0, *, times) -> Result:
        times = np.atleast_1d(np.asarray(times, dtype=float))
        X = E3.propagate(self.generator(), _values(state0, self.n, "state0"), times)
        return Result(final_state=X[np.argmax(times)], times=times, states=X,
                      trajectory={"total": X.sum(axis=1)}, meta={"params": self.params})

    def analytic(self, quantity: str, *, x0=None):
        if quantity != "stationary":
            raise ValueError(f"unknown analytic quantity {quantity!r}")
        if x0 is None:
            raise ValueError("stationary needs x0")
        Q = self.generator().T  # rates i -> j of the walk whose law the mass follows
        rates = sparse.csr_array(Q - sparse.diags_array(Q.diagonal()))
        out = np.asarray(rates.sum(axis=1)).ravel()
        lam = 1.5 * out.max() if out.max() > 0 else 1.0
        P = sparse.csr_array(sparse.identity(self.n) + (rates - sparse.diags_array(out)) / lam)
        return float(np.sum(x0)) * E3.stationary_distribution(P)


# =========================================================================== PM-033
@implements("PM-033", engine="E3")
class FractionalDiffusion(Model):
    """Fractional diffusion: transport by a fractional power of the Laplacian.

    Standard form (Riascos & Mateos, "Fractional dynamics on networks:
    emergence of anomalous diffusion and Levy flights", Phys. Rev. E 90,
    032809 (2014), https://doi.org/10.1103/physreve.90.032809), on a connected
    undirected graph with Laplacian ``L = Q diag(mu) Q^T``::

        dx/dt = -D L^g x,  L^g = Q diag(mu^g) Q^T,  0 < g <= 1

    For ``g < 1`` the off-diagonal entries of ``L^g`` are negative between
    every pair of nodes of a connected graph: transport becomes long range.
    ``g = 1`` is Laplacian diffusion (PM-031). Computed by dense
    eigendecomposition (``N <= 3000``), so ``simulate`` is exact.

    Analytic:

    * ``"fractional_laplacian"`` - ``L^g`` (dense).
    * ``"fractional_degree"`` - ``k_i^(g) = (L^g)_ii``.
    * ``"walk_matrix"`` - Riascos and Mateos's fractional random walk
      ``W = I - diag(k^(g))^{-1} L^g`` (row-stochastic).
    * ``"stationary"`` - ``mean(x0)`` at every node.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, g: float, D: float = 1.0):
        super().__init__(substrate)
        A = _undirected(substrate, "fractional diffusion")
        if self.n > 3000:
            raise ValueError("fractional diffusion uses a dense eigendecomposition (N <= 3000)")
        if csgraph.connected_components(A, directed=False)[0] != 1:
            raise ValueError("fractional diffusion needs a connected graph")
        if not (0 < g <= 1):
            raise ValueError("the fractional exponent g must lie in (0, 1]")
        if not (np.isfinite(D) and D >= 0):
            raise ValueError("D must be finite and non-negative")
        mu, Q = np.linalg.eigh(laplacian(A).toarray())
        mu[mu < 1e-10 * max(1.0, mu.max())] = 0.0  # the zero mode exactly: 0**g = 0, (1e-16)**g is not
        self.g, self.D = float(g), float(D)
        self._mu, self._Q = mu, Q
        self.Lg = (Q * mu ** self.g) @ Q.T
        self.params = {"g": self.g, "D": self.D}

    def initial_state(self, *, values=None, node: int | None = None, mass: float = 1.0) -> np.ndarray:
        return _point_or_values(self.n, values, node, mass)

    def simulate(self, state0, *, times) -> Result:
        times = np.atleast_1d(np.asarray(times, dtype=float))
        c = self._Q.T @ _values(state0, self.n, "state0")
        X = (np.exp(-self.D * np.outer(times, self._mu ** self.g)) * c) @ self._Q.T
        return Result(final_state=X[np.argmax(times)], times=times, states=X,
                      trajectory={"total": X.sum(axis=1)}, meta={"params": self.params})

    def analytic(self, quantity: str, *, x0=None):
        if quantity == "fractional_laplacian":
            return self.Lg.copy()
        if quantity == "fractional_degree":
            return np.diag(self.Lg).copy()
        if quantity == "walk_matrix":
            k = np.diag(self.Lg)
            return np.eye(self.n) - self.Lg / k[:, None]
        if quantity == "stationary":
            if x0 is None:
                raise ValueError("stationary needs x0")
            return np.full(self.n, float(np.mean(x0)))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== PM-148
@implements("PM-148", engine="E3")
class QuantumWalk(Model):
    """Continuous-time quantum walk.

    Standard form (Mulken & Blumen, "Continuous-time quantum walks: models for
    coherent transport on complex networks", Phys. Rep. 502, 37 (2011),
    https://doi.org/10.1016/j.physrep.2011.01.002): the amplitude vector
    evolves as ``psi(t) = exp(-i H t) psi(0)`` with Hamiltonian ``H = L``,
    the Laplacian of the undirected graph (``hamiltonian="adjacency"`` uses
    ``H = A``). Transition probabilities are
    ``pi_kj(t) = |<k| exp(-i H t) |j>|^2``.

    ``simulate`` propagates the (complex) state exactly on E3;
    ``trajectory["probability"]`` holds ``|psi(t)|^2``.

    Analytic:

    * ``"transition_probability"`` - ``pi_kj(t)`` matrix at time ``t``.
    * ``"long_time_average"`` - ``chi_kj = sum_lambda |<k| P_lambda |j>|^2``
      over the eigenspace projectors ``P_lambda`` of ``H``.
    * ``"complete_graph_return"`` - on ``K_N`` with ``H = L``:
      ``|1/N + (N-1)/N e^{-i N t}|^2``.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, hamiltonian: str = "laplacian"):
        super().__init__(substrate)
        A = _undirected(substrate, "the quantum walk")
        if hamiltonian == "laplacian":
            H = laplacian(A)
        elif hamiltonian == "adjacency":
            H = sparse.csr_array(A)
        else:
            raise ValueError("hamiltonian must be 'laplacian' or 'adjacency'")
        self.H, self.hamiltonian = sparse.csr_array(H), hamiltonian
        self.params = {"hamiltonian": hamiltonian}

    def initial_state(self, *, node: int | None = None, amplitudes=None) -> np.ndarray:
        """Localised at ``node``, or given (normalised) ``amplitudes``."""
        if (node is None) == (amplitudes is None):
            raise ValueError("give exactly one of node, amplitudes")
        if node is not None:
            psi = np.zeros(self.n, dtype=complex)
            psi[node] = 1.0
            return psi
        psi = _values(amplitudes, self.n, "amplitudes", complex)
        if not np.isclose(np.linalg.norm(psi), 1.0):
            raise ValueError("amplitudes must have unit norm")
        return psi

    def simulate(self, state0, *, times) -> Result:
        times = np.atleast_1d(np.asarray(times, dtype=float))
        Psi = E3.propagate(sparse.csr_array(-1j * self.H), np.asarray(state0, dtype=complex), times)
        return Result(final_state=Psi[np.argmax(times)], times=times, states=Psi,
                      trajectory={"probability": np.abs(Psi) ** 2, "norm": np.linalg.norm(Psi, axis=1)},
                      meta={"params": self.params})

    def _eig(self):
        if self.n > 3000:
            raise ValueError("dense results are limited to N <= 3000")
        return np.linalg.eigh(self.H.toarray())

    def analytic(self, quantity: str, *, t: float | None = None, tol: float = 1e-9):
        if quantity == "transition_probability":
            if t is None:
                raise ValueError("give t")
            w, V = self._eig()
            U = (V * np.exp(-1j * w * t)) @ V.T
            return np.abs(U) ** 2
        if quantity == "long_time_average":
            w, V = self._eig()
            chi = np.zeros((self.n, self.n))
            start = 0
            while start < self.n:
                stop = start + 1
                while stop < self.n and w[stop] - w[start] < tol * max(1.0, abs(w[start])):
                    stop += 1
                Pl = V[:, start:stop] @ V[:, start:stop].T
                chi += Pl ** 2
                start = stop
            return chi
        if quantity == "complete_graph_return":
            if t is None:
                raise ValueError("give t")
            N = self.n
            return np.abs(1 / N + (N - 1) / N * np.exp(-1j * N * np.asarray(t, dtype=float))) ** 2
        raise ValueError(f"unknown analytic quantity {quantity!r}")
