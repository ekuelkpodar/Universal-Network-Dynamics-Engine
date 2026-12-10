"""Excitation (memory) kernels for self-exciting point processes.

Every kernel ``phi`` is a probability density on ``[0, inf)`` (it integrates
to 1), so the amplitude that multiplies it is the expected number of direct
offspring (the branching ratio). The classic Hawkes (1971) parametrisation
``a * exp(-b t)`` corresponds to ``alpha = a / b`` with
``ExponentialKernel(beta=b)``.

All kernels here are non-increasing, which Ogata thinning relies on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Kernel(ABC):
    #: names of the parameters, in the order of :attr:`params`
    param_names: tuple[str, ...]
    #: True if phi is non-increasing on [0, inf)
    monotone: bool = True

    @property
    @abstractmethod
    def params(self) -> tuple[float, ...]: ...

    @abstractmethod
    def bounds(self) -> list[tuple[float | None, float | None]]:
        """Admissible range of each parameter (for estimation)."""

    @abstractmethod
    def with_params(self, *values: float) -> "Kernel": ...

    @abstractmethod
    def pdf(self, t) -> np.ndarray:
        """phi(t), zero for t < 0."""

    @abstractmethod
    def cdf(self, t) -> np.ndarray:
        """Integral of phi from 0 to t, zero for t <= 0."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, size) -> np.ndarray:
        """Delays drawn from phi."""

    def mean(self) -> float:
        return np.inf

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v:g}" for k, v in zip(self.param_names, self.params))
        return f"{type(self).__name__}({args})"


class ExponentialKernel(Kernel):
    """``phi(t) = beta exp(-beta t)``."""

    param_names = ("beta",)

    def __init__(self, beta: float):
        if not (np.isfinite(beta) and beta > 0):
            raise ValueError("beta must be positive and finite")
        self.beta = float(beta)

    @property
    def params(self):
        return (self.beta,)

    def bounds(self):
        return [(1e-8, None)]

    def with_params(self, beta):
        return ExponentialKernel(beta)

    def pdf(self, t):
        t = np.asarray(t, dtype=float)
        return np.where(t >= 0, self.beta * np.exp(-self.beta * np.maximum(t, 0)), 0.0)

    def cdf(self, t):
        t = np.asarray(t, dtype=float)
        return -np.expm1(-self.beta * np.maximum(t, 0))

    def sample(self, rng, size):
        return rng.exponential(1.0 / self.beta, size)

    def mean(self):
        return 1.0 / self.beta


class PowerLawKernel(Kernel):
    """Omori-type power law (Lomax density)::

        phi(t) = (p - 1) c^(p-1) / (t + c)^p,   c > 0, p > 1

    The memory kernel of the "epidemic response" model of online attention
    (Crane & Sornette 2008) and of ETAS, normalised to integrate to 1.
    """

    param_names = ("c", "p")

    def __init__(self, c: float, p: float):
        if not (np.isfinite(c) and c > 0):
            raise ValueError("c must be positive and finite")
        if not (np.isfinite(p) and p > 1):
            raise ValueError("p must exceed 1 (otherwise phi is not integrable)")
        self.c, self.p = float(c), float(p)

    @property
    def params(self):
        return (self.c, self.p)

    def bounds(self):
        return [(1e-8, None), (1.0 + 1e-6, None)]

    def with_params(self, c, p):
        return PowerLawKernel(c, p)

    def pdf(self, t):
        t = np.asarray(t, dtype=float)
        logv = np.log(self.p - 1) + (self.p - 1) * np.log(self.c) - self.p * np.log(np.maximum(t, 0) + self.c)
        return np.where(t >= 0, np.exp(logv), 0.0)  # log space: no overflow for very large t

    def cdf(self, t):
        t = np.maximum(np.asarray(t, dtype=float), 0)
        return -np.expm1((self.p - 1) * np.log(self.c / (t + self.c)))

    def sample(self, rng, size):
        u = 1.0 - rng.random(size)  # (0, 1]
        return self.c * (u ** (-1.0 / (self.p - 1)) - 1.0)

    def mean(self):
        return self.c / (self.p - 2) if self.p > 2 else np.inf
