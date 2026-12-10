"""The substrate interface that engines and models depend on.

Engines only ever talk to a :class:`Substrate`. Every accessor takes an optional
time ``t``; a static graph ignores it, and a future temporal substrate will use
it to return the adjacency in force at time ``t``. Multilayer, higher-order and
adaptive substrates will be further subclasses with their own extra accessors
(layers, hyperedges, rewiring hooks); a model declares the substrate kinds it
accepts, so engines never need to change when those are added.

Convention: ``A[i, j]`` is the weight of the directed edge ``i -> j``.
For an undirected substrate ``A`` is symmetric.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from scipy import sparse


class Substrate(ABC):
    #: Substrate kind; matches the workbook substrate columns
    #: ("static", "temporal", "multilayer", "higher_order", "adaptive").
    kind: ClassVar[str]

    @property
    @abstractmethod
    def n_nodes(self) -> int: ...

    @property
    @abstractmethod
    def directed(self) -> bool: ...

    @abstractmethod
    def adjacency(self, t: float | None = None) -> sparse.csr_array:
        """Weighted adjacency, ``A[i, j]`` = weight of ``i -> j``, as CSR."""

    @abstractmethod
    def adjacency_transpose(self, t: float | None = None) -> sparse.csr_array:
        """``A.T`` as CSR, so in-neighbour rows are cheap to read."""

    # ----------------------------------------------------------------- derived
    def out_neighbors(self, i: int, t: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(targets, weights)`` of edges leaving node ``i``."""
        A = self.adjacency(t)
        s, e = A.indptr[i], A.indptr[i + 1]
        return A.indices[s:e], A.data[s:e]

    def in_neighbors(self, i: int, t: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(sources, weights)`` of edges entering node ``i``."""
        AT = self.adjacency_transpose(t)
        s, e = AT.indptr[i], AT.indptr[i + 1]
        return AT.indices[s:e], AT.data[s:e]

    def out_degree(self, weighted: bool = False, t: float | None = None) -> np.ndarray:
        A = self.adjacency(t)
        return np.asarray(A.sum(axis=1)).ravel() if weighted else np.diff(A.indptr)

    def in_degree(self, weighted: bool = False, t: float | None = None) -> np.ndarray:
        AT = self.adjacency_transpose(t)
        return np.asarray(AT.sum(axis=1)).ravel() if weighted else np.diff(AT.indptr)

    def has_negative_weights(self, t: float | None = None) -> bool:
        return bool((self.adjacency(t).data < 0).any())

    def __len__(self) -> int:
        return self.n_nodes
