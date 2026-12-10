"""Reproducible randomness.

Every stochastic call in unde takes an explicit ``rng`` that is either a
``numpy.random.Generator`` or a seed. ``None`` is rejected on purpose: an
unseeded run cannot be reproduced.
"""

from __future__ import annotations

import numpy as np

RngLike = int | np.integer | np.random.SeedSequence | np.random.Generator


def as_generator(rng: RngLike) -> np.random.Generator:
    """Return a Generator. A Generator is passed through (not copied), so
    successive calls continue its stream; an int or SeedSequence seeds a new one."""
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        raise TypeError("rng is required for stochastic calls: pass a seed or numpy.random.Generator")
    if isinstance(rng, (bool, float)):
        raise TypeError(f"rng must be an int seed, SeedSequence or Generator, got {type(rng).__name__}")
    if isinstance(rng, (int, np.integer, np.random.SeedSequence)):
        return np.random.default_rng(rng)
    raise TypeError(f"rng must be an int seed, SeedSequence or Generator, got {type(rng).__name__}")


def spawn(rng: RngLike, n: int) -> list[np.random.Generator]:
    """``n`` statistically independent child generators (for replicates)."""
    return as_generator(rng).spawn(n)
