"""E2 Monotone activation.

Frontier expansion in synchronous generations: nodes switch on at most once
and never switch off. Generation 0 is the seed set; generation ``g+1`` is
computed from the nodes that activated in generation ``g`` (the frontier).

Two rule kinds plug in:

* :class:`EdgeTrialRule` (Independent-Cascade-like): each arc ``u -> v`` out of a
  newly active ``u`` into an inactive ``v`` gets exactly one trial.
* :class:`ThresholdRule` (Linear-Threshold-like): when ``u`` activates, every
  out-neighbour ``v`` accumulates ``increment(u -> v)``; an inactive ``v``
  activates once its accumulated influence reaches its threshold
  (``influence >= threshold``, with a relative tolerance of ``1e-12`` to absorb
  floating-point summation error).

Nodes are evaluated only when an in-neighbour activates, so a node with no
active in-neighbour never activates by itself.

Arcs are identified by their position in the substrate's CSR adjacency
(``A.data[arc]``), so rules can carry per-arc parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.rng import RngLike, as_generator
from ..substrates.base import Substrate

THRESHOLD_RTOL = 1e-12


@runtime_checkable
class EdgeTrialRule(Protocol):
    def trial(self, src: np.ndarray, dst: np.ndarray, arc: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
        """Boolean success mask for one trial on each arc ``src[k] -> dst[k]``."""
        ...


@runtime_checkable
class ThresholdRule(Protocol):
    thresholds: np.ndarray

    def increment(self, src: np.ndarray, dst: np.ndarray, arc: np.ndarray) -> np.ndarray:
        """Influence added to ``dst[k]`` when ``src[k]`` activates."""
        ...


@dataclass
class E2Run:
    active: np.ndarray            # bool, final
    activation_step: np.ndarray   # int, -1 if never activated
    new_per_step: np.ndarray      # number activated in each generation (index 0 = seeds)
    n_steps: int                  # generations with at least one activation, after the seeds
    stop_reason: str              # "quiescent" or "max_steps"


def out_arcs(sub: Substrate, frontier: np.ndarray, t: float | None = None):
    """All arcs leaving ``frontier``: ``(src, dst, arc)`` arrays."""
    A = sub.adjacency(t)
    starts = A.indptr[frontier]
    lens = A.indptr[frontier + 1] - starts
    total = int(lens.sum())
    if total == 0:
        e = np.empty(0, dtype=np.int64)
        return e, e, e
    offs = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
    arc = np.repeat(starts, lens) + offs
    return np.repeat(frontier, lens), A.indices[arc].astype(np.int64), arc


def expand(sub: Substrate, seeds, rule: EdgeTrialRule | ThresholdRule, *,
           rng: RngLike | None = None, max_steps: int | None = None) -> E2Run:
    """Run frontier expansion from ``seeds`` (node indices or a boolean mask).

    ``rng`` is required for stochastic rules; deterministic rules may omit it.
    """
    n = sub.n_nodes
    seeds = np.asarray(seeds)
    if seeds.dtype == bool:
        if seeds.shape != (n,):
            raise ValueError(f"seed mask must have shape ({n},)")
        seeds = np.flatnonzero(seeds)
    seeds = np.unique(seeds.astype(np.int64))
    if seeds.size and (seeds[0] < 0 or seeds[-1] >= n):
        raise ValueError("seed index out of range")
    gen = as_generator(rng) if rng is not None else None

    if isinstance(rule, ThresholdRule) and hasattr(rule, "thresholds"):
        mode = "threshold"
        theta = np.asarray(rule.thresholds, dtype=float)
        if theta.shape != (n,):
            raise ValueError(f"thresholds must have shape ({n},)")
        influence = np.zeros(n)
        tol = THRESHOLD_RTOL * np.maximum(1.0, np.abs(theta))
    elif isinstance(rule, EdgeTrialRule):
        mode = "trial"
    else:
        raise TypeError("rule must be an EdgeTrialRule or a ThresholdRule")

    active = np.zeros(n, dtype=bool)
    step_of = np.full(n, -1, dtype=np.int64)
    active[seeds] = True
    step_of[seeds] = 0
    new_counts = [len(seeds)]
    frontier = seeds
    g = 0
    reason = "quiescent"
    while frontier.size:
        if max_steps is not None and g >= max_steps:
            reason = "max_steps"
            break
        src, dst, arc = out_arcs(sub, frontier)
        live = ~active[dst]
        src, dst, arc = src[live], dst[live], arc[live]
        if mode == "trial":
            ok = np.asarray(rule.trial(src, dst, arc, gen), dtype=bool)
            newly = np.unique(dst[ok])
        else:
            np.add.at(influence, dst, rule.increment(src, dst, arc))
            cand = np.unique(dst)
            newly = cand[influence[cand] >= theta[cand] - tol[cand]]
        if newly.size == 0:
            break
        g += 1
        active[newly] = True
        step_of[newly] = g
        new_counts.append(newly.size)
        frontier = newly
    return E2Run(active=active, activation_step=step_of, new_per_step=np.asarray(new_counts),
                 n_steps=g, stop_reason=reason)
