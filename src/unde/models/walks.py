"""Random walks on engine E3 (family D): the simple random walk (PM-027),
the maximal entropy random walk (PM-166), the non-backtracking random walk
(PM-167), the Levy random walk (PM-030), the continuous-time random walk
(PM-028) and extreme events of many walkers (PM-204).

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

    def _stationary(self) -> np.ndarray:
        return E3.stationary_distribution(self.P)

    def analytic(self, quantity: str, *, x0=None, t=None, target: int | None = None):
        """``"distribution"`` (exact ``(P^T)^t x0``), ``"stationary"``,
        ``"return_time"`` (Kac: ``1 / pi_i``) and ``"hitting_time"`` (expected
        steps to first reach ``target``: ``h = 1 + P h`` off the target)."""
        if quantity == "distribution":
            if x0 is None or t is None:
                raise ValueError("distribution needs x0 and t")
            return self._distribution(x0, t)
        if quantity == "stationary":
            return self._stationary()
        if quantity == "return_time":
            return 1.0 / self._stationary()
        if quantity == "hitting_time":
            if target is None or not (0 <= target < self.n):
                raise ValueError("give a target node")
            keep = np.ones(self.n)
            keep[target] = 0.0
            M = sparse.csr_array(sparse.diags_array(keep) @ self.P @ sparse.diags_array(keep))
            return E3.solve(M, keep)
        return self._extra_analytic(quantity)

    def _extra_analytic(self, quantity: str):
        raise ValueError(f"unknown analytic quantity {quantity!r}")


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

    * ``"distribution"``, ``"return_time"``, ``"hitting_time"`` - as for :class:`RandomWalk`.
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

    def _stationary(self) -> np.ndarray:
        return self.psi ** 2

    def _extra_analytic(self, quantity: str):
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


# =========================================================================== PM-030
@implements("PM-030", engine="E3")
class LevyWalk(_NodeWalk):
    """Levy random walk: long-range hops with a power law in graph distance.

    Standard form (Riascos & Mateos, "Long-range navigation on complex
    networks using Levy random walks", Phys. Rev. E 86, 056110 (2012),
    https://doi.org/10.1103/physreve.86.056110): on a connected undirected
    graph with shortest-path (hop) distances ``d_ij``, a walker at ``i`` jumps
    to any ``j != i`` with probability ``d_ij^{-alpha} / sum_{l != i} d_il^{-alpha}``.
    As ``alpha -> inf`` only neighbours remain: the simple random walk (PM-027).
    Dense (``N <= 3000``).

    Analytic: as :class:`RandomWalk`, with the closed-form stationary law
    ``pi_i = D_i / sum_l D_l``, ``D_i = sum_{j != i} d_ij^{-alpha}`` (the
    weights are symmetric, so the walk is reversible).
    """

    def __init__(self, substrate, *, alpha: float):
        super().__init__(substrate)
        A = _require_undirected_connected(substrate, "the Levy walk")
        if self.n > 3000:
            raise ValueError("the Levy walk uses dense distances (N <= 3000)")
        if self.n < 2:
            raise ValueError("need at least two nodes")
        if not (np.isfinite(alpha) and alpha >= 0):
            raise ValueError("alpha must be finite and non-negative")
        d = csgraph.shortest_path(A, unweighted=True, directed=False)
        W = np.zeros_like(d)
        off = ~np.eye(self.n, dtype=bool)
        W[off] = d[off] ** (-float(alpha))
        self.alpha, self._Dw = float(alpha), W.sum(axis=1)
        self.P = sparse.csr_array(W / self._Dw[:, None])
        self.params = {"alpha": self.alpha}

    def _stationary(self) -> np.ndarray:
        return self._Dw / self._Dw.sum()


# =========================================================================== PM-028
@implements("PM-028", engine="E3")
class ContinuousTimeRandomWalk(_NodeWalk):
    """Continuous-time random walk (CTRW) with arbitrary waiting times.

    Standard form (Montroll & Weiss, "Random walks on lattices. II",
    J. Math. Phys. 6, 167 (1965), https://doi.org/10.1063/1.1704269): the
    walker hops with the transition matrix ``P`` of :class:`RandomWalk`
    (weighted, optional laziness), and successive hops are separated by
    independent waiting times drawn from ``waiting`` (a frozen
    ``scipy.stats`` distribution on ``(0, inf)``; exponential by default).
    Exponential waiting times make it Markovian (Laplacian-type diffusion);
    others give anomalous dynamics.

    ``simulate(state0, times=, rng=)`` returns positions at the observation
    times (``states[k, w]``) and ``meta["n_jumps"]``.

    Analytic: ``"distribution"`` at time ``t`` (non-integer allowed) is
    ``sum_n P(N(t) = n) (P^T)^n x0``, with the jump count law exact for
    exponential and gamma waiting times
    (``P(N(t) >= n) = P(Gamma(n k, theta) <= t)``); plus the embedded walk's
    ``"stationary"``, ``"return_time"`` and ``"hitting_time"`` (in hops).
    """

    def __init__(self, substrate, *, waiting=None, laziness: float = 0.0):
        super().__init__(substrate)
        from scipy import stats

        walk = RandomWalk(substrate, laziness=laziness)
        self.P = walk.P
        self.waiting = stats.expon() if waiting is None else waiting
        if not hasattr(self.waiting, "rvs") or self.waiting.support()[0] < 0:
            raise ValueError("waiting must be a frozen scipy.stats distribution on (0, inf)")
        self.params = {"laziness": float(laziness), "waiting": self.waiting.dist.name}

    def simulate(self, state0, *, times, rng: RngLike, max_jumps: int = 1_000_000) -> Result:
        gen = as_generator(rng)
        times = np.atleast_1d(np.asarray(times, dtype=float))
        if np.any(times < 0):
            raise ValueError("times must be non-negative")
        start = np.asarray(state0, dtype=np.int64).ravel()
        W, t_end = start.size, float(times.max())
        clocks = np.zeros(W)
        jump_times = []
        while (clocks <= t_end).any():
            if len(jump_times) >= max_jumps:
                raise RuntimeError("max_jumps reached before the last observation time")
            clocks = clocks + self.waiting.rvs(size=W, random_state=gen)
            jump_times.append(clocks.copy())
        J = np.array(jump_times) if jump_times else np.empty((0, W))
        counts = (J[None, :, :] <= times[:, None, None]).sum(axis=1)  # (n_times, W) jumps by each time
        paths = E3.sample_chain(self.P, start, int(counts.max(initial=0)), gen)
        pos = paths[counts, np.arange(W)[None, :]]
        return Result(final_state=pos[np.argmax(times)], times=times, states=pos,
                      meta={"n_jumps": counts, "params": self.params})

    def jump_count_law(self, t: float, tol: float = 1e-15) -> np.ndarray:
        """``P(N(t) = n)`` for ``n = 0, 1, ...`` (exponential or gamma waiting times)."""
        from scipy import stats

        name = self.waiting.dist.name
        if name not in ("expon", "gamma"):
            raise ValueError("the jump-count law is exact only for exponential or gamma waiting times")
        if self.waiting.support()[0] != 0:
            raise ValueError("shifted waiting times are not supported")
        mean, var = (float(v) for v in self.waiting.stats("mv"))
        shape, scale = mean ** 2 / var, var / mean  # gamma(shape, scale); exponential has shape 1
        surv = [1.0]  # P(N(t) >= n)
        n = 1
        while surv[-1] > tol:
            surv.append(float(stats.gamma.cdf(t, n * shape, scale=scale)))
            n += 1
        surv = np.array(surv + [0.0])
        return surv[:-1] - surv[1:]

    def analytic(self, quantity: str, *, x0=None, t=None, target: int | None = None):
        if quantity == "distribution":
            if x0 is None or t is None:
                raise ValueError("distribution needs x0 and t")
            ts = np.atleast_1d(np.asarray(t, dtype=float))
            out = []
            for tk in ts:
                pn = self.jump_count_law(float(tk))
                out.append(pn @ self._distribution(x0, np.arange(pn.size)))
            return np.array(out)
        return super().analytic(quantity, x0=x0, t=t, target=target)


# =========================================================================== PM-204
@implements("PM-204", engine="E3")
class ExtremeEventsOfWalkers(_NodeWalk):
    """Extreme events in the load of many independent random walkers.

    Standard form (Kishore, Santhanam & Amritkar, "Extreme events on complex
    networks", Phys. Rev. Lett. 106, 188701 (2011),
    https://doi.org/10.1103/physrevlett.106.188701): ``W`` independent simple
    random walkers on a connected undirected graph; the load ``f_i(t)`` is the
    number of walkers at ``i``. In the stationary state ``f_i`` is
    ``Binomial(W, p_i)``, ``p_i = s_i / sum(s)``. An extreme event at ``i`` is
    ``f_i > q_i = <f_i> + m sigma_i``, ``m`` the threshold in standard deviations.

    ``simulate(state0, n_steps=, rng=, m=)`` returns ``trajectory["load"]``
    (``(n_steps+1, N)``) and ``trajectory["extreme"]`` (boolean). Start walkers
    from the stationary law with ``initial_state(distribution=pi, ...)``.

    Analytic: ``"mean_load"`` ``W p``, ``"std_load"`` ``sqrt(W p (1-p))``,
    ``"threshold"`` ``q`` and ``"extreme_probability"``
    ``P(f_i > q_i) = 1 - F_Bin(floor(q_i))`` (need ``n_walkers`` and ``m``),
    plus the walk quantities of :class:`RandomWalk`.
    """

    def __init__(self, substrate, *, laziness: float = 0.0):
        super().__init__(substrate)
        _require_undirected_connected(substrate, "the extreme-event model")
        self.P = RandomWalk(substrate, laziness=laziness).P
        s = np.asarray(substrate.adjacency().sum(axis=1)).ravel()
        self.p = s / s.sum()
        self.params = {"laziness": float(laziness)}

    def _stationary(self) -> np.ndarray:
        return self.p.copy()

    def threshold(self, n_walkers: int, m: float) -> np.ndarray:
        mean = n_walkers * self.p
        return mean + m * np.sqrt(mean * (1 - self.p))

    def simulate(self, state0, *, n_steps: int, rng: RngLike, m: float = 2.0) -> Result:
        paths = E3.sample_chain(self.P, state0, n_steps, rng)
        W = paths.shape[1]
        load = np.stack([np.bincount(row, minlength=self.n) for row in paths])
        return Result(final_state=load[-1], times=np.arange(n_steps + 1), states=paths,
                      trajectory={"load": load, "extreme": load > self.threshold(W, m)},
                      meta={"n_walkers": W, "m": m, "params": self.params})

    def analytic(self, quantity: str, *, n_walkers: int | None = None, m: float | None = None, **kw):
        from scipy import stats

        if quantity in ("mean_load", "std_load", "threshold", "extreme_probability"):
            if n_walkers is None:
                raise ValueError(f"{quantity} needs n_walkers")
            W = int(n_walkers)
            if quantity == "mean_load":
                return W * self.p
            if quantity == "std_load":
                return np.sqrt(W * self.p * (1 - self.p))
            if m is None:
                raise ValueError(f"{quantity} needs m")
            q = self.threshold(W, m)
            if quantity == "threshold":
                return q
            return stats.binom.sf(np.floor(q), W, self.p)
        return super().analytic(quantity, **kw)
