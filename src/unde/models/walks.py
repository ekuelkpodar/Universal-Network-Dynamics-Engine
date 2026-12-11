"""Random walks on engine E3 (family D): the simple random walk (PM-027),
the maximal entropy random walk (PM-166) and the non-backtracking random walk (PM-167).

Each walk is a Markov chain with an explicit sparse transition matrix ``P``.
``simulate`` samples walker paths (the workbook lists the walks as stochastic
"position" models); ``analytic("distribution")`` propagates the exact
position distribution ``x_{t+1} = P^T x_t`` on E3.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as spla

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..core.rng import RngLike, as_generator
from ..engines import e3_linear as E3
from ..substrates.operators import row_normalize


def _require_undirected_connected(sub, who: str) -> sparse.csr_array:
    A = sub.adjacency()
    if sub.directed or abs(A - A.T).max() > 0:
        raise ValueError(f"{who} needs an undirected graph")
    if sub.has_negative_weights():
        raise ValueError(f"{who} needs non-negative weights")
    if csgraph.connected_components(A, directed=False)[0] != 1:
        raise ValueError(f"{who} needs a connected graph")
    return A


class _NodeWalk(Model):
    """Shared plumbing for walks whose chain lives on the nodes."""

    capabilities = frozenset({Capability.ANALYTIC})
    P: sparse.csr_array

    def transition_matrix(self) -> sparse.csr_array:
        return self.P

    def initial_state(self, *, node: int | None = None, nodes=None, n_walkers: int = 1,
                      distribution=None, rng: RngLike | None = None) -> np.ndarray:
        """Walker start positions: ``n_walkers`` at ``node``, explicit ``nodes``,
        or ``n_walkers`` drawn from ``distribution`` (needs ``rng``)."""
        if sum(v is not None for v in (node, nodes, distribution)) != 1:
            raise ValueError("give exactly one of node, nodes, distribution")
        if node is not None:
            return np.full(int(n_walkers), int(node), dtype=np.int64)
        if nodes is not None:
            return np.asarray(nodes, dtype=np.int64).ravel().copy()
        p = np.asarray(distribution, dtype=float)
        if rng is None:
            raise ValueError("drawing from a distribution needs rng")
        return as_generator(rng).choice(self.n, size=int(n_walkers), p=p / p.sum())

    def simulate(self, state0, *, n_steps: int, rng: RngLike) -> Result:
        """Sample ``n_steps`` steps of every walker; ``states[t, w]`` is walker ``w``'s node at step ``t``."""
        paths = E3.sample_chain(self.P, state0, n_steps, rng)
        return Result(final_state=paths[-1], times=np.arange(n_steps + 1), states=paths,
                      meta={"params": self.params})

    def _distribution(self, x0, t) -> np.ndarray:
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (self.n,):
            raise ValueError(f"x0 must have length {self.n}")
        t = np.atleast_1d(np.asarray(t))
        if np.any(t < 0) or np.any(t != np.round(t)):
            raise ValueError("t must be non-negative integers")
        it = E3.iterate(sparse.csr_array(self.P.T), x0, n_iter=int(t.max()), record=True)
        return it.trajectory[t.astype(int)]


# =========================================================================== PM-027
@implements("PM-027", engine="E3")
class RandomWalk(_NodeWalk):
    """Discrete-time random walk.

    Standard form (Masuda, Porter & Lambiotte, Phys. Rep. 716, 1 (2017),
    https://doi.org/10.1016/j.physrep.2017.07.007): a walker at ``i`` moves to
    out-neighbour ``j`` with probability ``P[i, j] = A[i, j] / s_i``
    (``s_i`` = out-strength). Weights give the weighted or biased walk;
    ``laziness`` ``l`` makes it stay put with probability ``l`` (the lazy
    walk ``l I + (1 - l) P``, which removes periodicity). A node with no
    out-edges keeps the walker (absorbing).

    Analytic:

    * ``"distribution"`` - exact ``x_t = (P^T)^t x0`` for integer times ``t``.
    * ``"stationary"`` - ``pi P = pi`` (needs one closed class); on a
      connected undirected graph ``pi_i = s_i / sum(s)``.
    * ``"return_time"`` - Kac's mean return time ``1 / pi_i``.
    * ``"hitting_time"`` - expected steps to first reach ``target`` from
      every node: ``h = 1 + P h`` off the target, ``h_target = 0`` (solved on E3).
    """

    def __init__(self, substrate, *, laziness: float = 0.0):
        super().__init__(substrate)
        if substrate.has_negative_weights():
            raise ValueError("random walks need non-negative weights")
        if not (0 <= laziness < 1):
            raise ValueError("laziness must lie in [0, 1)")
        P, dangling = row_normalize(substrate)
        P = sparse.csr_array((1 - laziness) * P + sparse.diags_array(laziness + (1 - laziness) * dangling))
        P.eliminate_zeros()
        self.P, self.laziness = P, float(laziness)
        self.params = {"laziness": self.laziness, "n_absorbing": int(dangling.sum())}

    def analytic(self, quantity: str, *, x0=None, t=None, target: int | None = None):
        if quantity == "distribution":
            if x0 is None or t is None:
                raise ValueError("distribution needs x0 and t")
            return self._distribution(x0, t)
        if quantity == "stationary":
            return E3.stationary_distribution(self.P)
        if quantity == "return_time":
            return 1.0 / E3.stationary_distribution(self.P)
        if quantity == "hitting_time":
            if target is None or not (0 <= target < self.n):
                raise ValueError("give a target node")
            keep = np.ones(self.n)
            keep[target] = 0.0
            M = sparse.csr_array(sparse.diags_array(keep) @ self.P @ sparse.diags_array(keep))
            return E3.solve(M, keep)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== PM-166
@implements("PM-166", engine="E3")
class MaximalEntropyRandomWalk(_NodeWalk):
    """Maximal entropy random walk (MERW).

    Standard form (Burda, Duda, Luck & Waclaw, "Localization of the maximal
    entropy random walk", Phys. Rev. Lett. 102, 160602 (2009),
    https://doi.org/10.1103/physrevlett.102.160602): with ``lambda`` the
    largest eigenvalue of the (symmetric, non-negative, connected) adjacency
    ``A`` and ``psi > 0`` its eigenvector,
    ``P[i, j] = A[i, j] psi_j / (lambda psi_i)``. On a 0/1 graph every path of
    length ``t`` from ``i`` to ``j`` then has the same probability
    ``psi_j / (lambda^t psi_i)``, and the entropy rate reaches its maximum ``ln lambda``.

    Analytic:

    * ``"distribution"`` - exact ``x_t`` as for :class:`RandomWalk`.
    * ``"stationary"`` - ``pi_i = psi_i^2`` (``psi`` normalised to unit length).
    * ``"entropy_rate"`` - ``-sum_i pi_i sum_j P_ij ln P_ij``.
    * ``"max_entropy_rate"`` - ``ln lambda`` (the value for a 0/1 graph).
    """

    def __init__(self, substrate):
        super().__init__(substrate)
        A = _require_undirected_connected(substrate, "MERW")
        if self.n == 1:
            raise ValueError("MERW needs at least two nodes")
        if self.n <= 500:
            w, V = np.linalg.eigh(A.toarray())
            lam, psi = w[-1], V[:, -1]
        else:
            w, V = spla.eigsh(A, k=1, which="LA")
            lam, psi = w[0], V[:, 0]
        psi = np.abs(psi)
        if np.any(psi <= 0):
            raise ValueError("the Perron vector must be positive (is the graph connected?)")
        self.lam, self.psi = float(lam), psi / np.linalg.norm(psi)
        self.P = sparse.csr_array(sparse.diags_array(1 / (self.lam * self.psi)) @ A @ sparse.diags_array(self.psi))
        self.params = {"lambda": self.lam}

    def analytic(self, quantity: str, *, x0=None, t=None):
        if quantity == "distribution":
            if x0 is None or t is None:
                raise ValueError("distribution needs x0 and t")
            return self._distribution(x0, t)
        if quantity == "stationary":
            return self.psi ** 2
        if quantity == "entropy_rate":
            P = sparse.coo_array(self.P)
            return float(-(self.psi[P.row] ** 2 * P.data * np.log(P.data)).sum())
        if quantity == "max_entropy_rate":
            return float(np.log(self.lam))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== PM-167
@implements("PM-167", engine="E3")
class NonBacktrackingWalk(Model):
    """Non-backtracking random walk.

    Standard form (Alon, Benjamini, Lubetzky & Sodin, "Non-backtracking random
    walks mix faster", Commun. Contemp. Math. 9, 585 (2007),
    https://doi.org/10.1142/s0219199707002551): a walker that arrived at
    ``v`` from ``u`` moves to a neighbour ``w != u`` with probability
    ``A[v, w] / sum_{w' != u} A[v, w']`` (uniform on a 0/1 graph). At a node
    of degree 1 it must go back. The walk is a Markov chain on directed arcs
    ``u -> v`` (``arcs()``) with the non-backtracking (Hashimoto) structure.

    ``simulate`` takes start arcs (``initial_state``) and returns node
    positions ``states[t, w]``; ``meta["arcs"]`` holds the arc path.

    Analytic:

    * ``"arc_stationary"`` - stationary law on arcs (uniform on a 0/1 graph
      with minimum degree 2, since the arc chain is then doubly stochastic).
    * ``"stationary"`` - the node law (arc law summed by head node):
      ``deg_i / 2m`` on such a graph, the same as the simple random walk.
    * ``"hashimoto_spectrum"`` - on a ``d``-regular 0/1 graph, the eigenvalues
      of the non-backtracking matrix ``B`` from the adjacency spectrum
      (Ihara-Bass): ``mu^2 - lambda mu + (d - 1) = 0`` for each eigenvalue
      ``lambda`` of ``A``, plus ``+1`` and ``-1`` each ``m - n`` times
      (``m`` edges). The walk's matrix is ``B / (d - 1)``.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate):
        super().__init__(substrate)
        A = _require_undirected_connected(substrate, "the non-backtracking walk")
        A = sparse.csr_array(A)
        A.sort_indices()
        if A.diagonal().any():
            raise ValueError("self-loops are not supported")
        coo = sparse.coo_array(A)
        order = np.lexsort((coo.col, coo.row))
        tail, head, w = coo.row[order], coo.col[order], coo.data[order]
        self._tail, self._head, self._w = tail, head, w
        n_arcs = tail.size
        arc_id = sparse.csr_array((np.arange(n_arcs) + 1, (tail, head)), shape=A.shape)
        rows, cols, vals = [], [], []
        indptr = A.indptr
        for e in range(n_arcs):
            u, v = tail[e], head[e]
            nb = A.indices[indptr[v]:indptr[v + 1]]
            wt = A.data[indptr[v]:indptr[v + 1]]
            ok = nb != u
            if not ok.any():  # dead end: go back
                ok = np.ones_like(ok)
            nxt = np.asarray(arc_id[[v] * int(ok.sum()), nb[ok]]).ravel() - 1
            rows.extend([e] * nxt.size)
            cols.extend(nxt.tolist())
            vals.extend((wt[ok] / wt[ok].sum()).tolist())
        self.P = sparse.csr_array((vals, (rows, cols)), shape=(n_arcs, n_arcs))
        self._arc_id = arc_id
        self.params = {"n_arcs": n_arcs}

    def arcs(self) -> np.ndarray:
        """``(n_arcs, 2)`` array of arcs ``(tail, head)``; row index = arc id."""
        return np.column_stack([self._tail, self._head])

    def transition_matrix(self) -> sparse.csr_array:
        """Row-stochastic transition matrix on arcs."""
        return self.P

    def initial_state(self, *, arcs=None, node: int | None = None, n_walkers: int = 1,
                      rng: RngLike | None = None) -> np.ndarray:
        """Start arc ids: explicit ``arcs`` (ids or ``(tail, head)`` pairs), or
        ``n_walkers`` at ``node`` with a uniformly random incoming arc (needs ``rng``)."""
        if (arcs is None) == (node is None):
            raise ValueError("give exactly one of arcs, node")
        if arcs is not None:
            a = np.asarray(arcs, dtype=np.int64)
            if a.ndim == 2:
                ids = np.asarray(self._arc_id[a[:, 0], a[:, 1]]).ravel() - 1
                if np.any(ids < 0):
                    raise ValueError("not every pair is an arc of the graph")
                return ids
            return a.ravel().copy()
        if rng is None:
            raise ValueError("a random incoming arc needs rng")
        incoming = np.flatnonzero(self._head == node)
        return as_generator(rng).choice(incoming, size=int(n_walkers))

    def simulate(self, state0, *, n_steps: int, rng: RngLike) -> Result:
        arcs = E3.sample_chain(self.P, state0, n_steps, rng)
        nodes = self._head[arcs]
        return Result(final_state=nodes[-1], times=np.arange(n_steps + 1), states=nodes,
                      meta={"arcs": arcs, "params": self.params})

    def analytic(self, quantity: str):
        if quantity == "arc_stationary":
            return E3.stationary_distribution(self.P)
        if quantity == "stationary":
            return np.bincount(self._head, weights=E3.stationary_distribution(self.P), minlength=self.n)
        if quantity == "hashimoto_spectrum":
            A = self.substrate.adjacency()
            deg = np.diff(A.indptr)
            if not (np.all(A.data == 1) and np.all(deg == deg[0])):
                raise ValueError("the Ihara-Bass form here is for a regular 0/1 graph")
            d, m = int(deg[0]), int(A.nnz // 2)
            lam = np.linalg.eigvalsh(A.toarray())
            disc = np.sqrt((lam ** 2 - 4 * (d - 1)).astype(complex))
            mus = np.concatenate([(lam + disc) / 2, (lam - disc) / 2,
                                  np.ones(m - self.n), -np.ones(m - self.n)])
            return mus
        raise ValueError(f"unknown analytic quantity {quantity!r}")
