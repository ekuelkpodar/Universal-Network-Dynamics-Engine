"""Family B, cascade and threshold models, on engine E2.

All three are progressive (monotone): active nodes stay active. Arc ``u -> v``
in the substrate means ``u`` can influence ``v``. For an undirected graph
every edge works in both directions.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..core.rng import RngLike, as_generator
from ..core.state import seed_mask
from ..engines import e2_monotone as E2


class _Progressive(Model):
    def initial_state(self, *, seeds=None, count: int | None = None,
                      fraction: float | None = None, rng: RngLike | None = None) -> np.ndarray:
        """Boolean activation mask: the seed set (indices/mask, random ``count`` or ``fraction``)."""
        return seed_mask(self.n, seeds=seeds, count=count, fraction=fraction, rng=rng)

    def _result(self, run: E2.E2Run, meta: dict) -> Result:
        steps = np.arange(len(run.new_per_step))
        return Result(
            final_state=run.active, times=steps,
            trajectory={"new": run.new_per_step, "active": np.cumsum(run.new_per_step)},
            meta={"activation_step": run.activation_step, "n_steps": run.n_steps,
                  "stop_reason": run.stop_reason, **meta},
        )

    @staticmethod
    def _state(state0, n) -> np.ndarray:
        s = np.asarray(state0)
        if s.shape != (n,):
            raise ValueError(f"state must be a boolean mask of shape ({n},)")
        if s.dtype != bool:
            if not np.isin(s, (0, 1)).all():
                raise ValueError("state must be boolean (0/1)")
            s = s.astype(bool)
        return s


# =========================================================================== IC
class _CoinTrials:
    def __init__(self, p_arc: np.ndarray):
        self.p = p_arc

    def trial(self, src, dst, arc, rng):
        if rng is None:
            raise TypeError("rng is required for a stochastic cascade (or pass live_edges)")
        return rng.random(len(arc)) < self.p[arc]


class _LiveEdgeTrials:
    def __init__(self, live: np.ndarray):
        self.live = live

    def trial(self, src, dst, arc, rng):
        return self.live[arc]


@implements("PM-015", engine="E2")
class IndependentCascade(_Progressive):
    """Independent Cascade.

    Standard form (Goldenberg, Libai & Muller, "Talk of the network",
    Marketing Letters 12, 211 (2001), https://doi.org/10.1023/a:1011122126881;
    formalised by Kempe, Kleinberg & Tardos, KDD 2003,
    https://doi.org/10.1145/956750.956769): when ``u`` becomes active at step
    ``t`` it gets a single chance to activate each inactive out-neighbour
    ``v``, succeeding independently with probability ``p_uv``; successes are
    active at ``t + 1``. The process stops when a step activates nobody.

    ``p`` may be a scalar, an array with one probability per arc (in the
    substrate's CSR order, ``adjacency().data``), ``"weights"`` (use the edge
    weights, which must lie in [0, 1]) or ``"weighted_cascade"`` (``p_uv =
    1 / in-degree(v)``, the Weighted Cascade variant merged into this entry).

    Live-edge form: the final active set has the same distribution as the set
    reachable from the seeds when each arc is kept independently with
    probability ``p_uv`` (Kempe et al. 2003). :meth:`sample_live_edges` draws
    such a mask and ``simulate(..., live_edges=mask)`` runs the cascade with
    those coins, which couples IC to bond percolation exactly.
    """

    def __init__(self, substrate, *, p):
        super().__init__(substrate)
        A = substrate.adjacency()
        if isinstance(p, str):
            if p == "weights":
                p_arc = A.data.astype(float)
            elif p == "weighted_cascade":
                indeg = substrate.in_degree()
                p_arc = 1.0 / indeg[A.indices]
            else:
                raise ValueError(f"unknown p spec {p!r}")
        else:
            p_arr = np.asarray(p, dtype=float)
            if p_arr.ndim == 0:
                p_arc = np.full(A.nnz, float(p_arr))
            elif p_arr.shape == (A.nnz,):
                p_arc = p_arr.copy()
            else:
                raise ValueError(f"p must be a scalar or have one entry per arc ({A.nnz})")
        if not (np.all(np.isfinite(p_arc)) and np.all((p_arc >= 0) & (p_arc <= 1))):
            raise ValueError("edge probabilities must lie in [0, 1]")
        self.p_arc = p_arc
        self.params = {"p": p if isinstance(p, str) or np.ndim(p) == 0 else "per-arc"}

    def sample_live_edges(self, rng: RngLike) -> np.ndarray:
        """Boolean mask over arcs: arc kept with probability ``p_uv``."""
        return as_generator(rng).random(self.p_arc.size) < self.p_arc

    def simulate(self, state0, *, rng: RngLike | None = None, live_edges=None,
                 max_steps: int | None = None) -> Result:
        seeds = self._state(state0, self.n)
        if live_edges is not None:
            live = np.asarray(live_edges, dtype=bool)
            if live.shape != self.p_arc.shape:
                raise ValueError("live_edges must have one entry per arc")
            rule = _LiveEdgeTrials(live)
        else:
            if rng is None:
                raise TypeError("rng is required (or pass live_edges)")
            rule = _CoinTrials(self.p_arc)
        run = E2.expand(self.substrate, seeds, rule, rng=rng, max_steps=max_steps)
        return self._result(run, {"params": self.params})


# =========================================================================== LT
class _WeightedThreshold:
    def __init__(self, w_arc, thresholds):
        self.w = w_arc
        self.thresholds = thresholds

    def increment(self, src, dst, arc):
        return self.w[arc]


@implements("PM-019", engine="E2")
class LinearThreshold(_Progressive):
    """Linear Threshold.

    Standard form (Kempe, Kleinberg & Tardos, KDD 2003,
    https://doi.org/10.1145/956750.956769, building on Granovetter, "Threshold
    models of collective behavior", Am. J. Sociol. 83, 1420 (1978),
    https://doi.org/10.1086/226707, the workbook's Source): each arc ``u -> v``
    has weight ``w_uv >= 0`` with ``sum_u w_uv <= 1`` for every ``v``; each node
    draws a threshold ``theta_v ~ U(0, 1]``; inactive ``v`` activates when
    ``sum_{active u} w_uv >= theta_v``.

    ``weights``: ``"uniform"`` (default, ``w_uv = 1 / in-degree(v)``),
    ``"graph"`` (the edge weights, checked against the constraint), or an
    array with one weight per arc in CSR order.

    Thresholds are drawn per run from ``rng`` unless given explicitly via
    ``simulate(..., thresholds=...)`` (any positive values; fixed thresholds
    make the model deterministic).
    """

    def __init__(self, substrate, *, weights="uniform"):
        super().__init__(substrate)
        A = substrate.adjacency()
        if isinstance(weights, str):
            if weights == "uniform":
                w = 1.0 / substrate.in_degree()[A.indices]
            elif weights == "graph":
                w = A.data.astype(float)
            else:
                raise ValueError(f"unknown weights spec {weights!r}")
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != (A.nnz,):
                raise ValueError(f"weights must have one entry per arc ({A.nnz})")
        if not np.all(np.isfinite(w)) or (w < 0).any():
            raise ValueError("LT weights must be finite and non-negative")
        incoming = np.bincount(A.indices, weights=w, minlength=self.n)
        bad = np.flatnonzero(incoming > 1 + 1e-12)
        if bad.size:
            raise ValueError(f"LT needs incoming weight <= 1 at every node; violated at nodes {bad[:10].tolist()}")
        self.w_arc = w
        self.params = {"weights": weights if isinstance(weights, str) else "per-arc"}

    def sample_thresholds(self, rng: RngLike) -> np.ndarray:
        """``theta_v ~ U(0, 1]`` independently."""
        return 1.0 - as_generator(rng).random(self.n)

    def simulate(self, state0, *, rng: RngLike | None = None, thresholds=None,
                 max_steps: int | None = None) -> Result:
        seeds = self._state(state0, self.n)
        if thresholds is None:
            if rng is None:
                raise TypeError("rng is required to draw thresholds (or pass thresholds)")
            theta = self.sample_thresholds(rng)
        else:
            theta = np.asarray(thresholds, dtype=float)
            if theta.shape != (self.n,) or not np.all(theta > 0):
                raise ValueError(f"thresholds must be {self.n} positive values")
        run = E2.expand(self.substrate, seeds, _WeightedThreshold(self.w_arc, theta), max_steps=max_steps)
        return self._result(run, {"thresholds": theta, "params": self.params})


# =========================================================================== Watts
class _CountThreshold:
    def __init__(self, thresholds):
        self.thresholds = thresholds

    def increment(self, src, dst, arc):
        return np.ones(len(arc))


@implements("PM-020", engine="E2")
class WattsCascade(_Progressive):
    """Watts threshold cascade.

    Standard form (Watts, "A simple model of global cascades on random
    networks", PNAS 99, 5766 (2002), https://doi.org/10.1073/pnas.082090499):
    node ``v`` with ``k_v`` neighbours and threshold ``phi_v`` becomes active
    once at least a fraction ``phi_v`` of its neighbours are active
    (``m_v / k_v >= phi_v``). Edges are unweighted (weights are ignored); on a
    directed substrate neighbours are in-neighbours.

    ``phi``: a scalar or per-node array (fixed thresholds), or a callable
    ``phi(rng, n) -> array`` drawn afresh in each run (Watts draws thresholds
    from a distribution ``f(phi)``). Thresholds must be positive.

    Analytic results (configuration-model approximation using this substrate's
    degree sequence and its per-node thresholds, or ``degree_distribution`` and a
    scalar ``phi`` if given):

    * ``"cascade_condition"`` - ``sum_k k (k-1) rho_k p_k / z``; global cascades
      are possible when it exceeds 1 (Watts eq. 4), with ``rho_k`` the fraction
      of degree-``k`` nodes that are vulnerable (``phi <= 1/k``).
    * ``"global_cascade_probability"`` - the extended-vulnerable-cluster size
      ``S_e = 1 - sum_k p_k u^k`` where ``u`` is the smallest root of
      ``u = 1 - sum_k (k p_k / z) rho_k (1 - u^(k-1))``: the probability that
      one random seed triggers a global cascade.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, phi: float | np.ndarray | Callable):
        super().__init__(substrate)
        self.k = substrate.in_degree().astype(float)
        if callable(phi):
            self._phi_fixed, self._phi_sampler = None, phi
        else:
            arr = np.broadcast_to(np.asarray(phi, dtype=float), (self.n,)).copy()
            self._phi_fixed, self._phi_sampler = self._check_phi(arr), None
        self.params = {"phi": "sampled" if callable(phi) else phi}

    def _check_phi(self, phi):
        if phi.shape != (self.n,) or not np.all(np.isfinite(phi)) or not np.all(phi > 0):
            raise ValueError("phi must be positive and finite for every node")
        return phi

    def thresholds(self, rng: RngLike | None = None) -> np.ndarray:
        if self._phi_fixed is not None:
            return self._phi_fixed
        if rng is None:
            raise TypeError("rng is required to draw thresholds")
        return self._check_phi(np.asarray(self._phi_sampler(as_generator(rng), self.n), dtype=float))

    def simulate(self, state0, *, rng: RngLike | None = None, max_steps: int | None = None) -> Result:
        seeds = self._state(state0, self.n)
        gen = as_generator(rng) if rng is not None else None
        phi = self.thresholds(gen)
        # m_v / k_v >= phi_v  <=>  m_v >= phi_v k_v (k_v = 0 nodes never receive influence)
        run = E2.expand(self.substrate, seeds, _CountThreshold(phi * self.k), max_steps=max_steps)
        return self._result(run, {"phi": phi, "params": self.params})

    # ------------------------------------------------------------------ analytic
    def _vulnerability(self, degree_distribution, phi):
        if degree_distribution is not None:
            pk = np.asarray(degree_distribution, dtype=float)
            pk = pk / pk.sum()
            if phi is None:
                raise ValueError("give a scalar phi with degree_distribution")
            ks = np.arange(pk.size)
            rho = ((ks >= 1) & (phi * ks <= 1 + 1e-12)).astype(float)
            return ks, pk, rho
        if self._phi_fixed is None:
            raise ValueError("analytic results need fixed thresholds (or degree_distribution and phi)")
        kint = self.k.astype(int)
        ks = np.arange(kint.max() + 1)
        pk = np.bincount(kint, minlength=ks.size) / self.n
        vuln = (kint >= 1) & (self._phi_fixed * kint <= 1 + 1e-12)
        num = np.bincount(kint, weights=vuln.astype(float), minlength=ks.size)
        cnt = np.bincount(kint, minlength=ks.size)
        rho = np.divide(num, cnt, out=np.zeros(ks.size), where=cnt > 0)
        return ks, pk, rho

    def analytic(self, quantity: str, *, degree_distribution=None, phi: float | None = None):
        ks, pk, rho = self._vulnerability(degree_distribution, phi)
        z = float((ks * pk).sum())
        if z == 0:
            return 0.0
        if quantity == "cascade_condition":
            return float((ks * (ks - 1) * rho * pk).sum() / z)
        if quantity == "global_cascade_probability":
            qk = ks * pk / z
            km1 = np.maximum(ks - 1, 0)
            u = 0.0
            for _ in range(1_000_000):
                u_new = 1.0 - float((qk * rho * (1.0 - u ** km1)).sum())
                if abs(u_new - u) < 1e-15:
                    u = u_new
                    break
                u = u_new
            return float(1.0 - (pk * u ** ks).sum())
        raise ValueError(f"unknown analytic quantity {quantity!r}")
