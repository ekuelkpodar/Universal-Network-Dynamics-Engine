"""Opinion dynamics: the voter model (PM-045) on engine E1 and the
Friedkin-Johnsen model (PM-047) on engine E3."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..core.rng import RngLike
from ..core.state import seed_mask
from ..engines import e1_discrete as E1
from ..engines import e3_linear as E3
from ..substrates.operators import row_normalize
from .compartmental import _MarkovEpidemic


# =========================================================================== voter
@implements("PM-045", engine="E1")
class Voter(_MarkovEpidemic):
    """Voter model (binary opinions 0/1).

    Standard form (Holley & Liggett, "Ergodic theorems for weakly interacting
    infinite systems and the voter model", Ann. Probab. 3, 643 (1975),
    https://doi.org/10.1214/aop/1176996306; also Clifford & Sudbury 1973).
    Influence follows arcs, as in the epidemic models: ``A[j, i]`` is how much
    ``i`` listens to ``j``.

    * ``update="node"`` (default): each node, at rate 1, copies an
      in-neighbour ``j`` chosen with probability ``A[j, i] / s_i``. Node ``i``
      flips at rate (weight of disagreeing in-neighbours) / ``s_i``.
    * ``update="link"``: each arc ``j -> i`` fires at rate ``A[j, i]`` and
      ``i`` copies ``j``. Node ``i`` flips at rate (weight of disagreeing
      in-neighbours). On an undirected graph this is the "pick a random edge
      and a random direction" link update, with time scaled by the number of arcs.

    Nodes with no in-neighbours never change opinion.

    Analytic:

    * ``"consensus_probability"`` - probability that the run ends with
      everyone holding opinion 1, ``pi . x0``, where ``pi`` makes
      ``sum_i pi_i x_i`` a martingale: the stationary distribution of the
      listening walk (node update; ``pi_i ~ degree`` on undirected graphs), or
      of the continuous-time walk with rates ``A^T`` (link update; uniform on
      undirected graphs). Needs a single closed class of the listening graph.
    * ``"complete_graph_consensus_time"`` - exact expected time to consensus
      on the unweighted complete graph (node update) from ``k`` ones:
      ``sum_j [2 min(k,j) (N - max(k,j)) / N] (N - 1) / (2 j (N - j))``
      (expected visits of the symmetric birth-death chain times the holding time).
    """

    compartments = ("opinion0", "opinion1")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, update: str = "node"):
        super().__init__(substrate)
        self._check_weights()
        if update not in ("node", "link"):
            raise ValueError("update must be 'node' or 'link'")
        self.update = update
        self.params = {"update": update}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(2, (E1.Induced(0, 1, 1, 1.0), E1.Induced(1, 0, 0, 1.0)),
                                 normalize=self.update == "node")

    def initial_state(self, *, ones=None, count: int | None = None, fraction: float | None = None,
                      rng: RngLike | None = None) -> np.ndarray:
        """Opinion 1 at ``ones`` (indices or mask), a random ``count`` or ``fraction``; 0 elsewhere."""
        x = np.zeros(self.n, dtype=np.int64)
        x[seed_mask(self.n, seeds=ones, count=count, fraction=fraction, rng=rng)] = 1
        return x

    def martingale_weights(self) -> np.ndarray:
        """Weights ``pi`` with ``sum_i pi_i x_i`` a martingale (see class docstring).

        A node with no in-neighbours never changes; if there is exactly one,
        it is the only closed class and ``pi`` is its indicator. More than
        one closed class (e.g. two such nodes) raises, as consensus is then
        not certain."""
        B = self.substrate.adjacency_transpose()  # B[i, j] = A[j, i]: i listens to j
        P, frozen = row_normalize(B)
        if frozen.any():
            P = sparse.csr_array(P + sparse.diags_array(frozen.astype(float)))
        rho = E3.stationary_distribution(P)
        if self.update == "node" or frozen.any():
            return rho
        w = rho / np.asarray(B.sum(axis=1)).ravel()  # continuous-time walk: rho_i / (exit rate of i)
        return w / w.sum()

    def analytic(self, quantity: str, *, x0=None, k: int | None = None):
        if quantity == "consensus_probability":
            if x0 is None:
                raise ValueError("give x0")
            x = np.asarray(x0, dtype=float)
            if x.shape != (self.n,) or not np.all((x == 0) | (x == 1)):
                raise ValueError("x0 must be a 0/1 vector of length N")
            return float(self.martingale_weights() @ x)
        if quantity == "complete_graph_consensus_time":
            N = self.n
            if k is None or not (0 <= k <= N):
                raise ValueError("give k, the number of ones, in [0, N]")
            if self.update != "node":
                raise ValueError("the closed form is for node update")
            j = np.arange(1, N)
            visits = 2 * np.minimum(k, j) * (N - np.maximum(k, j)) / N
            return float(np.sum(visits * (N - 1) / (2 * j * (N - j))))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== FJ
@implements("PM-047", engine="E3")
class FriedkinJohnsen(Model):
    """Friedkin-Johnsen opinion dynamics (averaging with stubbornness).

    Standard form (Friedkin & Johnsen, "Social influence and opinions",
    J. Math. Sociol. 15, 193 (1990), https://doi.org/10.1080/0022250x.1990.9990069)::

        x(t+1) = Lambda W x(t) + (I - Lambda) u

    with the DeGroot trust matrix ``W = D_out^{-1} A`` (as PM-046: arc
    ``i -> j`` is the trust ``i`` places in ``j``), susceptibilities
    ``Lambda = diag(lambda)`` in ``[0, 1]`` and prejudices ``u``, by default
    the initial opinions (``u = x(0)``, as in the original). ``lambda = 1``
    everywhere is DeGroot (workbook: PM-047 generalizes PM-046).

    Analytic: ``"equilibrium"`` - ``x* = (I - Lambda W)^{-1} (I - Lambda) u``
    (exists when ``I - Lambda W`` is invertible, e.g. every closed class of
    ``W`` contains a node with ``lambda < 1``).
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, susceptibility):
        super().__init__(substrate)
        if substrate.has_negative_weights():
            raise ValueError("Friedkin-Johnsen needs non-negative trust weights")
        W, dangling = row_normalize(substrate)
        if dangling.any():
            raise ValueError(f"every node must trust someone; nodes {np.flatnonzero(dangling)[:10].tolist()} "
                             "have no out-edges (add self-loops for self-trust)")
        lam = np.asarray(susceptibility, dtype=float)
        if lam.ndim == 0:
            lam = np.full(self.n, float(lam))
        if lam.shape != (self.n,) or np.any(lam < 0) or np.any(lam > 1):
            raise ValueError(f"susceptibility must be a scalar or length-{self.n} array in [0, 1]")
        self.W, self.lam = W, lam
        self._M = sparse.csr_array(sparse.diags_array(lam) @ W)
        self.params = {"susceptibility": lam}

    def initial_state(self, *, values) -> np.ndarray:
        x = np.asarray(values, dtype=float)
        if x.shape != (self.n,):
            raise ValueError(f"values must have length {self.n}")
        return x.copy()

    def _prejudice(self, state0, prejudice) -> np.ndarray:
        u = np.asarray(state0 if prejudice is None else prejudice, dtype=float)
        if u.shape != (self.n,):
            raise ValueError(f"prejudice must have length {self.n}")
        return u

    def simulate(self, state0, *, prejudice=None, n_iter: int | None = None, tol: float = 1e-13,
                 max_iter: int = 100_000, record: bool = False) -> Result:
        """Iterate from ``state0`` (prejudice ``u = state0`` unless given)."""
        u = self._prejudice(state0, prejudice)
        it = E3.iterate(self._M, state0, b=(1 - self.lam) * u, n_iter=n_iter, tol=tol,
                        max_iter=max_iter, record=record)
        return Result(final_state=it.x, times=None if not record else np.arange(it.n_iter + 1),
                      states=it.trajectory,
                      meta={"n_iter": it.n_iter, "converged": it.converged, "residual": it.residual})

    def analytic(self, quantity: str, *, x0=None, prejudice=None):
        if quantity == "equilibrium":
            if x0 is None and prejudice is None:
                raise ValueError("give x0 or prejudice")
            u = self._prejudice(x0, prejudice)
            return E3.solve(self._M, (1 - self.lam) * u)
        raise ValueError(f"unknown analytic quantity {quantity!r}")
