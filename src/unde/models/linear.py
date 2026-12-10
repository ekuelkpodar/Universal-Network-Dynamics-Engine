"""Linear dynamics on engine E3: random walk with restart (family D),
Laplacian diffusion (family E) and DeGroot averaging (family H)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..engines import e3_linear as E3
from ..substrates.operators import laplacian, row_normalize


def _nonneg_weights(sub, who: str):
    if sub.has_negative_weights():
        raise ValueError(f"{who} needs non-negative edge weights")


def _distribution(v, n, what: str) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.shape != (n,) or (v < 0).any() or not np.isclose(v.sum(), 1.0, atol=1e-12):
        raise ValueError(f"{what} must be a probability vector of length {n}")
    return v


# =========================================================================== RWR
@implements("PM-029", engine="E3")
class RandomWalkWithRestart(Model):
    """Random walk with restart (personalised PageRank).

    Standard form (Tong, Faloutsos & Pan, "Fast random walk with restart and
    its applications", ICDM 2006, https://doi.org/10.1109/icdm.2006.70): a
    walker at ``i`` moves to out-neighbour ``j`` with probability
    ``(1 - r) P[i, j]``, ``P = D_out^{-1} A``, and jumps to the restart
    distribution ``e`` (uniform over the seed set by default) with
    probability ``r``. The state is the walker's distribution ``x``::

        x_{t+1} = (1 - r) P'^T x_t + r e

    where ``P'`` equals ``P`` except that dangling nodes (no out-edges) jump to
    ``e`` (the usual personalised-PageRank convention). The relevance scores
    are the stationary distribution ``pi = r (I - (1 - r) P'^T)^{-1} e``.

    (Tong et al. write ``r = c W r + (1 - c) e`` with column-normalised ``W``;
    their ``1 - c`` is ``r`` here and their ``W`` is ``P^T``.)
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, restart: float, seeds=None, restart_distribution=None):
        super().__init__(substrate)
        _nonneg_weights(substrate, "RWR")
        if not (0 < restart <= 1):
            raise ValueError("restart probability must lie in (0, 1]")
        if (seeds is None) == (restart_distribution is None):
            raise ValueError("give exactly one of seeds, restart_distribution")
        if seeds is not None:
            e = np.zeros(self.n)
            idx = np.unique(np.asarray(seeds, dtype=np.int64).ravel())
            if idx.size == 0 or idx.min() < 0 or idx.max() >= self.n:
                raise ValueError("seeds must be a non-empty set of node indices")
            e[idx] = 1.0 / idx.size
        else:
            e = _distribution(restart_distribution, self.n, "restart_distribution")
        self.r = float(restart)
        self.e = e
        P, dangling = row_normalize(substrate)
        if dangling.any():
            d_idx = np.flatnonzero(dangling)
            e_idx = np.flatnonzero(e)
            fix = sparse.csr_array(
                (np.tile(e[e_idx], d_idx.size), (np.repeat(d_idx, e_idx.size), np.tile(e_idx, d_idx.size))),
                shape=P.shape,
            )
            P = sparse.csr_array(P + fix)
        self.P = P  # row-stochastic P'
        self._M = sparse.csr_array((1 - self.r) * P.T)
        self.params = {"restart": self.r, "n_dangling": int(dangling.sum())}

    def initial_state(self, *, node: int | None = None, distribution=None) -> np.ndarray:
        """The walker's starting distribution: the restart distribution by
        default, a point mass at ``node``, or an explicit ``distribution``."""
        if node is not None and distribution is not None:
            raise ValueError("give at most one of node, distribution")
        if node is not None:
            x = np.zeros(self.n)
            x[node] = 1.0
            return x
        if distribution is not None:
            return _distribution(distribution, self.n, "distribution")
        return self.e.copy()

    def simulate(self, state0, *, n_iter: int | None = None, tol: float = 1e-13,
                 max_iter: int = 100_000, record: bool = False) -> Result:
        """Iterate the walker distribution, ``n_iter`` steps or until converged."""
        x0 = _distribution(state0, self.n, "state0")
        it = E3.iterate(self._M, x0, b=self.r * self.e, n_iter=n_iter, tol=tol,
                        max_iter=max_iter, record=record)
        return Result(final_state=it.x, times=None if not record else np.arange(it.n_iter + 1),
                      states=it.trajectory,
                      meta={"n_iter": it.n_iter, "converged": it.converged, "residual": it.residual,
                            "params": self.params})

    def analytic(self, quantity: str = "stationary"):
        if quantity == "stationary":
            return E3.solve(self._M, self.r * self.e)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== Laplacian
@implements("PM-031", engine="E3")
class LaplacianDiffusion(Model):
    """Graph Laplacian diffusion (heat equation on a graph).

    Standard form (Masuda, Porter & Lambiotte, "Random walks and diffusion on
    networks", Phys. Rep. 716, 1 (2017),
    https://doi.org/10.1016/j.physrep.2017.07.007)::

        dx/dt = -D L x

    with diffusion constant ``D``. ``convention="diffusion"`` (default):
    ``L = diag(out-strength) - A^T``, so quantity flows along ``i -> j`` at rate
    ``D A[i, j] x_i`` and ``sum(x)`` is conserved on any graph.
    ``convention="consensus"``: ``L = diag(out-strength) - A``, so
    ``dx_i/dt = D sum_j A[i, j] (x_j - x_i)`` (the consensus protocol of
    Olfati-Saber & Murray 2004, listed as an alias). The two coincide on
    undirected graphs.

    The solution ``x(t) = expm(-D L t) x0`` is computed exactly with
    ``expm_multiply`` (no time-stepping error).

    Analytic: ``"stationary"`` gives ``lim x(t)`` for a strongly connected
    graph: ``sum(x0) * pi`` (diffusion) or ``(pi . x0) * 1`` (consensus), where
    ``pi`` is the stationary distribution of the continuous-time walk with
    rates ``A``. On a connected undirected graph both reduce to ``mean(x0) * 1``.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, D: float = 1.0, convention: str = "diffusion"):
        super().__init__(substrate)
        _nonneg_weights(substrate, "Laplacian diffusion")
        if not (np.isfinite(D) and D >= 0):
            raise ValueError("D must be finite and non-negative")
        self.D = float(D)
        self.convention = convention
        self.L = laplacian(substrate, convention)
        self.params = {"D": self.D, "convention": convention}

    def generator(self) -> sparse.csr_array:
        """``G = -D L``, so that ``dx/dt = G x``."""
        return sparse.csr_array(-self.D * self.L)

    def initial_state(self, *, values=None, node: int | None = None, mass: float = 1.0) -> np.ndarray:
        """Explicit ``values``, or ``mass`` concentrated on ``node``."""
        if (values is None) == (node is None):
            raise ValueError("give exactly one of values, node")
        if values is not None:
            x = np.asarray(values, dtype=float)
            if x.shape != (self.n,):
                raise ValueError(f"values must have length {self.n}")
            return x.copy()
        x = np.zeros(self.n)
        x[node] = mass
        return x

    def simulate(self, state0, *, times) -> Result:
        times = np.atleast_1d(np.asarray(times, dtype=float))
        X = E3.propagate(self.generator(), state0, times)
        return Result(final_state=X[np.argmax(times)], times=times, states=X,
                      trajectory={"total": X.sum(axis=1)}, meta={"params": self.params})

    def _walk_stationary(self) -> np.ndarray:
        A = self.substrate.adjacency()
        out = np.asarray(A.sum(axis=1)).ravel()
        lam = float(out.max()) * 1.5 if out.max() > 0 else 1.0
        # uniformised jump chain of the continuous-time walk with rates A
        P = sparse.identity(self.n, format="csr") + (A - sparse.diags_array(out)) / lam
        return E3.stationary_distribution(P)

    def analytic(self, quantity: str, *, x0=None):
        if quantity != "stationary":
            raise ValueError(f"unknown analytic quantity {quantity!r}")
        if x0 is None:
            raise ValueError("stationary needs x0")
        x0 = np.asarray(x0, dtype=float)
        pi = self._walk_stationary()
        if self.D == 0:
            return x0.copy()
        if self.convention == "diffusion":
            return x0.sum() * pi
        return np.full(self.n, float(pi @ x0))


# =========================================================================== DeGroot
@implements("PM-046", engine="E3")
class DeGroot(Model):
    """DeGroot opinion averaging.

    Standard form (DeGroot, "Reaching a consensus", JASA 69, 118 (1974),
    https://doi.org/10.1080/01621459.1974.10480137)::

        x(t+1) = W x(t)

    with row-stochastic trust matrix ``W``. Here ``W = D_out^{-1} A``: arc
    ``i -> j`` with weight ``A[i, j]`` is the trust ``i`` places in ``j``, and
    self-loops give self-trust. Every node must trust someone (positive row sum).

    Analytic results:

    * ``"influence"`` - the left eigenvector ``pi`` of ``W`` for eigenvalue 1
      (``pi W = pi``, ``sum(pi) = 1``); unique when ``W`` has one closed class.
    * ``"consensus"`` - ``pi . x0``, the common limit when ``W`` is also
      aperiodic on that class (DeGroot 1974, Theorem 2).
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate):
        super().__init__(substrate)
        _nonneg_weights(substrate, "DeGroot")
        W, dangling = row_normalize(substrate)
        if dangling.any():
            raise ValueError(
                f"DeGroot needs every node to trust someone; nodes {np.flatnonzero(dangling)[:10].tolist()} "
                "have no out-edges (add self-loops for self-trust)"
            )
        self.W = W
        self.params = {}

    @classmethod
    def from_trust_matrix(cls, W) -> "DeGroot":
        """Build from an explicit (row-stochastic or positive-row) trust matrix."""
        from ..substrates import StaticGraph

        return cls(StaticGraph.from_scipy(W, directed=True))

    def trust_matrix(self) -> sparse.csr_array:
        return self.W

    def initial_state(self, *, values) -> np.ndarray:
        x = np.asarray(values, dtype=float)
        if x.shape != (self.n,):
            raise ValueError(f"values must have length {self.n}")
        return x.copy()

    def simulate(self, state0, *, n_iter: int | None = None, tol: float = 1e-13,
                 max_iter: int = 100_000, record: bool = False) -> Result:
        it = E3.iterate(self.W, state0, n_iter=n_iter, tol=tol, max_iter=max_iter, record=record)
        return Result(final_state=it.x, times=None if not record else np.arange(it.n_iter + 1),
                      states=it.trajectory,
                      meta={"n_iter": it.n_iter, "converged": it.converged, "residual": it.residual})

    def analytic(self, quantity: str, *, x0=None):
        if quantity == "influence":
            return E3.stationary_distribution(self.W)
        if quantity == "consensus":
            if x0 is None:
                raise ValueError("consensus needs x0")
            return float(E3.stationary_distribution(self.W) @ np.asarray(x0, dtype=float))
        raise ValueError(f"unknown analytic quantity {quantity!r}")
