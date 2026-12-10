"""Helpers for building initial states."""

from __future__ import annotations

import numpy as np

from .rng import RngLike, as_generator


def seed_mask(n: int, *, seeds=None, count: int | None = None, fraction: float | None = None,
              rng: RngLike | None = None) -> np.ndarray:
    """Boolean mask of seed nodes. Give exactly one of:

    * ``seeds`` - node indices or a boolean mask (deterministic);
    * ``count`` - that many nodes chosen uniformly without replacement (needs ``rng``);
    * ``fraction`` - ``round(fraction * n)`` nodes chosen the same way (needs ``rng``).
    """
    given = [x is not None for x in (seeds, count, fraction)]
    if sum(given) != 1:
        raise ValueError("give exactly one of seeds, count, fraction")
    mask = np.zeros(n, dtype=bool)
    if seeds is not None:
        s = np.asarray(seeds)
        if s.dtype == bool:
            if s.shape != (n,):
                raise ValueError(f"seed mask must have shape ({n},)")
            return s.copy()
        s = s.astype(np.int64).ravel()
        if s.size and (s.min() < 0 or s.max() >= n):
            raise ValueError("seed index out of range")
        mask[s] = True
        return mask
    if fraction is not None:
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        count = int(round(fraction * n))
    if not 0 <= count <= n:
        raise ValueError(f"count must be in [0, {n}]")
    if rng is None:
        raise TypeError("rng is required to choose random seeds")
    mask[as_generator(rng).choice(n, size=count, replace=False)] = True
    return mask
