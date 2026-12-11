"""Opinion dynamics: the voter (PM-045), noisy voter (PM-109), q-voter
(PM-105), zealot voter (PM-174) and majority-vote (PM-108) models on engine
E1, and the Friedkin-Johnsen model (PM-047) on engine E3."""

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


def _complete_graph_birth_death(N: int, rate01, rate10, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rates ``k -> k+1`` and ``k -> k-1`` of the number of ones on the
    unweighted complete graph ``K_N`` for a fraction-of-neighbours rule: a 0
    with ``k`` ones among its ``N - 1`` neighbours flips at
    ``rate01(k / (N - 1))``, a 1 at ``rate10((N - k) / (N - 1))``."""
    if N < 2:
        raise ValueError("need N >= 2")
    return (N - k) * rate01(k / (N - 1)), k * rate10((N - k) / (N - 1))


def _complete_graph_binary_stationary(N: int, rate01, rate10) -> np.ndarray:
    """Exact stationary law of the number of ones on ``K_N`` (an irreducible birth-death chain)."""
    up, _ = _complete_graph_birth_death(N, rate01, rate10, np.arange(N))
    _, down = _complete_graph_birth_death(N, rate01, rate10, np.arange(1, N + 1))
    return E1.birth_death_stationary(up, down)


# =========================================================================== noisy voter
@implements("PM-109", engine="E1")
class NoisyVoter(Voter):
    """Noisy voter model: voter copying plus spontaneous opinion changes.

    Standard form (Kirman, "Ants, rationality, and recruitment", Q. J. Econ.
    108, 137 (1993), https://doi.org/10.2307/2118498, and Granovetter-Soong;
    workbook cites the review arXiv:2507.11521): each node copies as in the
    voter model (PM-045, ``update="node"`` or ``"link"``) with its rate scaled
    by ``copy_rate`` ``h``, and independently switches to the other opinion
    at rate ``noise_rate`` ``a``. ``a = 0`` is the voter model.

    The noise makes the chain ergodic: there is no absorbing consensus.

    Analytic:

    * ``"mean_relaxation"`` - exact ``E[pi . x(t)] = 1/2 + (pi . x0 - 1/2) e^{-2 a t}``
      with ``pi`` the voter martingale weights (``martingale_weights()``):
      copying leaves ``pi . x`` a martingale, and the noise pulls every
      ``E[x_i]`` toward 1/2 at rate ``2a``. Arrays of ``t`` are accepted.
    * ``"complete_graph_stationary"`` - exact stationary law of the number
      of ones on the unweighted complete graph (node update; birth-death chain).
    """

    def __init__(self, substrate, *, noise_rate: float, copy_rate: float = 1.0, update: str = "node"):
        super().__init__(substrate, update=update)
        self.a = float(noise_rate)
        self.h = float(copy_rate)
        for name, v in (("noise_rate", self.a), ("copy_rate", self.h)):
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be a finite non-negative number")
        self.params = {"update": update, "noise_rate": self.a, "copy_rate": self.h}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(2, (E1.Induced(0, 1, 1, self.h), E1.Induced(1, 0, 0, self.h),
                                     E1.Spontaneous(0, 1, self.a), E1.Spontaneous(1, 0, self.a)),
                                 normalize=self.update == "node")

    def _can_absorb(self) -> bool:
        return self.a == 0

    def analytic(self, quantity: str, *, x0=None, t=None):
        if quantity == "mean_relaxation":
            if x0 is None or t is None:
                raise ValueError("mean_relaxation needs x0 and t")
            m0 = Voter.analytic(self, "consensus_probability", x0=x0)
            return 0.5 + (m0 - 0.5) * np.exp(-2 * self.a * np.asarray(t, dtype=float))
        if quantity == "complete_graph_stationary":
            if self.update != "node":
                raise ValueError("the closed form is for node update")
            a, h = self.a, self.h
            return _complete_graph_binary_stationary(self.n, lambda f: a + h * f, lambda f: a + h * f)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== q-voter
@implements("PM-105", engine="E1")
class QVoter(_MarkovEpidemic):
    """Nonlinear q-voter model with noise.

    Standard form (Castellano, Munoz & Pastor-Satorras, "Nonlinear q-voter
    model", Phys. Rev. E 80, 041129 (2009), https://doi.org/10.1103/physreve.80.041129):
    an updated node draws ``q`` in-neighbours with repetition (with probability
    ``A[j, i] / s_i`` each). If they all hold the same opinion, the node adopts
    it; otherwise it flips with probability ``eps``. A node whose in-neighbour
    fraction holding the other opinion is ``f`` (and own-opinion fraction ``g``)
    therefore flips with probability ``f^q + eps (1 - f^q - g^q)``.
    ``q = 1, eps = 0`` is the voter model (PM-045). Nodes with no in-neighbours
    never change.

    The workbook gives discrete time: the default ``method="sequential"`` is
    random-sequential Monte Carlo with ``n_steps`` sweeps. ``method="gillespie"``
    is the continuous-time form (each node updates at rate 1).

    Analytic (homogeneous mean field ``dx/dt = F(x)`` for the fraction of ones):

    * ``"mean_field_rhs"`` - ``F(x) = (1-x)[x^q + eps c] - x[(1-x)^q + eps c]``,
      ``c = 1 - x^q - (1-x)^q``.
    * ``"critical_noise"`` - ``eps_c = (q-1) / (2^q - 2)``, where ``F'(1/2)``
      changes sign (for ``q >= 2``; from linearising ``F`` at ``x = 1/2``):
      the disordered state is stable for ``eps > eps_c``. Consensus (``x = 0, 1``)
      is always a fixed point.
    * ``"complete_graph_exit_probability"`` - exact probability, from each
      number of ones ``k = 0 .. N``, that the unweighted complete graph ends at
      all ones (birth-death chain; same for continuous time and for random
      updates with replacement). Consensus is absorbing for every ``eps``: a
      node whose sampled neighbours all agree with it never flips.
    """

    compartments = ("opinion0", "opinion1")
    capabilities = frozenset({Capability.ANALYTIC})
    default_method = "sequential"

    def __init__(self, substrate, *, q: int, eps: float):
        super().__init__(substrate)
        self._check_weights()
        if int(q) != q or q < 1:
            raise ValueError("q must be a positive integer")
        if not (0 <= eps <= 1):
            raise ValueError("eps must lie in [0, 1]")
        self.q, self.eps = int(q), float(eps)
        self.params = {"q": self.q, "eps": self.eps}

    def _flip(self, other: np.ndarray, own: np.ndarray) -> np.ndarray:
        fo, fs = other ** self.q, own ** self.q
        return fo + self.eps * np.maximum(1.0 - fo - fs, 0.0) * ((other + own) > 0)

    def rule(self) -> E1.TransitionRule:
        flip = self._flip
        return E1.TransitionRule(2, (E1.Dependent(0, 1, lambda c: flip(c[:, 1], c[:, 0])),
                                     E1.Dependent(1, 0, lambda c: flip(c[:, 0], c[:, 1]))), normalize=True)

    initial_state = Voter.initial_state

    def _can_absorb(self) -> bool:
        return self.eps == 0  # with noise, absorption can take exponentially long

    def analytic(self, quantity: str, *, x=None):
        q, eps = self.q, self.eps
        if quantity == "mean_field_rhs":
            if x is None:
                raise ValueError("give x")
            x = np.asarray(x, dtype=float)
            c = 1 - x ** q - (1 - x) ** q
            return (1 - x) * (x ** q + eps * c) - x * ((1 - x) ** q + eps * c)
        if quantity == "critical_noise":
            if q < 2:
                raise ValueError("there is no ordering transition for q = 1")
            return (q - 1) / (2 ** q - 2)
        if quantity == "complete_graph_exit_probability":
            r = lambda f: self._flip(f, 1 - f)  # noqa: E731
            up, down = _complete_graph_birth_death(self.n, r, r, np.arange(1, self.n))
            return E1.birth_death_exit_probability(up, down)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== zealots
@implements("PM-174", engine="E1")
class ZealotVoter(_MarkovEpidemic):
    """Voter model with zealots: nodes that never change opinion.

    Standard form (Mobilia, "Does a single zealot affect an infinite group of
    voters?", Phys. Rev. Lett. 91, 028701 (2003),
    https://doi.org/10.1103/physrevlett.91.028701; zealots of both opinions as
    in Mobilia, Petersen & Redner 2007). Free nodes follow the voter model
    (PM-045, ``update="node"`` or ``"link"``), copying any in-neighbour,
    zealots included. Zealots keep their opinion forever.

    E1 states: free 0 = 0, free 1 = 1, zealot 0 = 2, zealot 1 = 3. The
    trajectory has the free counts (``free0``, ``free1``), the zealot counts,
    and the total per opinion (``opinion0``, ``opinion1``).

    Analytic (exact, since expected opinions evolve linearly):

    * ``"mean_opinion"`` - stationary ``E[x_i]``: zealots fixed and every free
      node the weighted average of its in-neighbours (``x = P x``), solved on
      E3. Every free node must listen, directly or not, to some zealot.
    * ``"mean_trajectory"`` - ``E[x(t)]`` from ``x0``: ``dE[x_i]/dt =
      sum_j B[i, j](E[x_j] - E[x_i])`` on free nodes (``B = A^T``, row-normalised
      for node update), propagated on E3.
    * ``"complete_graph_stationary"`` - exact stationary law of the number of
      free nodes holding 1 on the unweighted complete graph, node update, with
      at least one zealot of each opinion (birth-death chain).
    """

    compartments = ("free0", "free1", "zealot0", "zealot1")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, zealots0=(), zealots1=(), update: str = "node"):
        super().__init__(substrate)
        self._check_weights()
        if update not in ("node", "link"):
            raise ValueError("update must be 'node' or 'link'")
        z0, z1 = self._mask(zealots0), self._mask(zealots1)
        if (z0 & z1).any():
            raise ValueError("a node cannot be a zealot of both opinions")
        self.z0, self.z1, self.update = z0, z1, update
        self.params = {"update": update, "n_zealots0": int(z0.sum()), "n_zealots1": int(z1.sum())}

    def _mask(self, nodes) -> np.ndarray:
        a = np.asarray(nodes)
        return seed_mask(self.n, seeds=a if a.dtype == bool else a.astype(np.int64))

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(4, (E1.Induced(0, 1, 1, 1.0), E1.Induced(0, 1, 3, 1.0),
                                     E1.Induced(1, 0, 0, 1.0), E1.Induced(1, 0, 2, 1.0)),
                                 normalize=self.update == "node")

    def initial_state(self, *, ones=None, count: int | None = None, fraction: float | None = None,
                      rng: RngLike | None = None) -> np.ndarray:
        """Free nodes: opinion 1 at ``ones``, a random ``count`` or ``fraction``
        of all nodes (zealots are then overwritten), 0 elsewhere; zealots as given."""
        x = seed_mask(self.n, seeds=ones, count=count, fraction=fraction, rng=rng).astype(np.int64)
        x[self.z0], x[self.z1] = 2, 3
        return x

    def opinions(self, state) -> np.ndarray:
        """0/1 opinions of an E1 state (zealot states mapped to their opinion)."""
        return np.asarray(state) % 2

    def simulate(self, state0, **run):
        x = np.asarray(state0)
        if not (np.array_equal(x == 2, self.z0) and np.array_equal(x == 3, self.z1)):
            raise ValueError("state0 must put the zealots (and only them) in states 2 and 3")
        res = super().simulate(state0, **run)
        res.trajectory["opinion0"] = res["free0"] + res["zealot0"]
        res.trajectory["opinion1"] = res["free1"] + res["zealot1"]
        return res

    def _can_absorb(self) -> bool:
        return not (self.z0.any() and self.z1.any())

    def _listening(self, normalize: bool):
        B = sparse.csr_array(self.substrate.adjacency_transpose())  # B[i, j] = A[j, i]
        if normalize:
            B, _ = row_normalize(B)
        zealot = self.z0 | self.z1
        keep = sparse.diags_array((~zealot).astype(float))
        return sparse.csr_array(keep @ B), zealot

    def analytic(self, quantity: str, *, x0=None, t=None):
        if quantity == "mean_opinion":
            M, zealot = self._listening(True)  # sum_j B_ij (x_j - x_i) = 0 for either update
            if not zealot.any():
                raise ValueError("mean_opinion needs at least one zealot")
            return E3.solve(M, self.z1.astype(float))
        if quantity == "mean_trajectory":
            if x0 is None or t is None:
                raise ValueError("mean_trajectory needs x0 and t")
            B, _ = self._listening(self.update == "node")
            G = B - sparse.diags_array(np.asarray(B.sum(axis=1)).ravel())
            return E3.propagate(G, self.opinions(x0).astype(float), np.atleast_1d(t))
        if quantity == "complete_graph_stationary":
            Z0, Z1 = int(self.z0.sum()), int(self.z1.sum())
            if self.update != "node" or Z0 == 0 or Z1 == 0:
                raise ValueError("the closed form is for node update with zealots of both opinions")
            N = self.n
            F = N - Z0 - Z1
            k = np.arange(F)  # free ones k -> k + 1
            up = (F - k) * (k + Z1) / (N - 1)
            down = (k + 1) * (F - k - 1 + Z0) / (N - 1)  # k + 1 -> k
            return E1.birth_death_stationary(up, down)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== majority vote
@implements("PM-108", engine="E1")
class MajorityVote(_MarkovEpidemic):
    """Majority-vote model with noise.

    Standard form (de Oliveira, "Isotropic majority-vote model on a square
    lattice", J. Stat. Phys. 66, 273 (1992), https://doi.org/10.1007/bf01060069):
    an updated node adopts the opinion held by the (weighted) majority of its
    in-neighbours with probability ``1 - q`` and the minority opinion with
    probability ``q``; on a tie it picks either with probability 1/2. So it
    flips with probability ``1 - q`` if the majority disagrees with it, ``q``
    if it agrees, 1/2 on a tie (including nodes with no in-neighbours).

    The workbook gives discrete time: the default ``method="sequential"`` is
    random-sequential Monte Carlo. ``method="gillespie"`` updates each node at rate 1.

    Analytic:

    * ``"complete_graph_stationary"`` - exact stationary law of the number of
      ones on the unweighted complete graph (continuous time; ``q > 0``).
    * ``"mean_field_order"`` - ``|m| = 1 - 2q`` (for ``q < 1/2``), the
      large-``N`` complete-graph magnetisation, from
      ``dx/dt = (1 - q) - x`` for ``x > 1/2``.
    """

    compartments = ("opinion0", "opinion1")
    capabilities = frozenset({Capability.ANALYTIC})
    default_method = "sequential"

    def __init__(self, substrate, *, q: float):
        super().__init__(substrate)
        self._check_weights()
        if not (0 <= q <= 1):
            raise ValueError("q must lie in [0, 1]")
        self.q = float(q)
        self.params = {"q": self.q}

    def _flip(self, other: np.ndarray, own: np.ndarray) -> np.ndarray:
        d = other - own
        tie = np.abs(d) <= 1e-12 * np.maximum(1.0, other + own)
        return np.where(tie, 0.5, np.where(d > 0, 1 - self.q, self.q))

    def rule(self) -> E1.TransitionRule:
        f = self._flip
        return E1.TransitionRule(2, (E1.Dependent(0, 1, lambda c: f(c[:, 1], c[:, 0])),
                                     E1.Dependent(1, 0, lambda c: f(c[:, 0], c[:, 1]))))

    initial_state = Voter.initial_state

    def _can_absorb(self) -> bool:
        return self.q == 0

    def analytic(self, quantity: str):
        if quantity == "complete_graph_stationary":
            if self.q == 0:
                raise ValueError("q = 0 has absorbing consensus states")
            r = lambda f: self._flip(f, 1 - f)  # noqa: E731
            return _complete_graph_binary_stationary(self.n, r, r)
        if quantity == "mean_field_order":
            return max(0.0, 1.0 - 2.0 * self.q)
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
