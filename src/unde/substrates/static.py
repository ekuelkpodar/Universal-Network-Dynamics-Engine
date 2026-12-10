"""Static weighted (optionally directed) graph backed by a scipy CSR matrix."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import ClassVar

import networkx as nx
import numpy as np
from scipy import sparse

from .base import Substrate


class StaticGraph(Substrate):
    """A fixed graph. ``A[i, j]`` is the weight of edge ``i -> j``.

    Weights must be finite and non-zero entries are edges (explicit zeros are
    dropped). Negative weights are allowed by the substrate; models that need
    non-negative weights check for them. Node labels are kept so results can
    be mapped back to the original graph.
    """

    kind: ClassVar[str] = "static"

    def __init__(self, A, *, directed: bool, nodes: Sequence[Hashable] | None = None):
        A = sparse.csr_array(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"adjacency must be square, got shape {A.shape}")
        A.eliminate_zeros()
        A.sum_duplicates()
        A.sort_indices()
        if not np.all(np.isfinite(A.data)):
            raise ValueError("adjacency contains non-finite weights")
        if not directed and (A != A.T).nnz > 0:
            raise ValueError("directed=False but the adjacency is not symmetric")
        n = A.shape[0]
        if nodes is None:
            nodes = list(range(n))
        nodes = list(nodes)
        if len(nodes) != n or len(set(nodes)) != n:
            raise ValueError("nodes must be n distinct labels")
        self._A = A
        self._AT = sparse.csr_array(A.T)
        self._AT.sort_indices()
        self._directed = bool(directed)
        self.nodes: list[Hashable] = nodes
        self.index: dict[Hashable, int] = {v: i for i, v in enumerate(nodes)}

    # ----------------------------------------------------------------- constructors
    @classmethod
    def from_networkx(cls, G: nx.Graph, weight: str | None = "weight",
                      nodelist: Sequence[Hashable] | None = None) -> "StaticGraph":
        """Build from a networkx graph. Missing weights default to 1.

        Multigraph parallel edges are summed. Undirected graphs give a
        symmetric adjacency.
        """
        nodelist = list(G.nodes()) if nodelist is None else list(nodelist)
        A = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight, format="csr", dtype=float)
        return cls(A, directed=G.is_directed(), nodes=nodelist)

    @classmethod
    def from_scipy(cls, A, *, directed: bool | None = None,
                   nodes: Sequence[Hashable] | None = None) -> "StaticGraph":
        """Build from a (sparse or dense) square matrix.

        If ``directed`` is None it is inferred: symmetric -> undirected.
        """
        A = sparse.csr_array(A, dtype=float)
        if directed is None:
            directed = A.shape[0] != A.shape[1] or (A != A.T).nnz > 0
        return cls(A, directed=directed, nodes=nodes)

    @classmethod
    def from_edges(cls, n: int, edges, *, directed: bool,
                   weights: Sequence[float] | None = None) -> "StaticGraph":
        """Build from integer edge pairs; undirected edges are added both ways."""
        edges = np.asarray(list(edges), dtype=int).reshape(-1, 2)
        w = np.ones(len(edges)) if weights is None else np.asarray(weights, dtype=float)
        r, c = edges[:, 0], edges[:, 1]
        if not directed:
            off = r != c
            r, c, w = np.r_[r, c[off]], np.r_[c, r[off]], np.r_[w, w[off]]
        A = sparse.coo_array((w, (r, c)), shape=(n, n)).tocsr()
        return cls(A, directed=directed)

    # ----------------------------------------------------------------- interface
    @property
    def n_nodes(self) -> int:
        return self._A.shape[0]

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def n_edges(self) -> int:
        """Number of stored directed arcs (an undirected edge counts twice, a self-loop once)."""
        return self._A.nnz

    def adjacency(self, t: float | None = None) -> sparse.csr_array:
        return self._A

    def adjacency_transpose(self, t: float | None = None) -> sparse.csr_array:
        return self._AT

    @property
    def has_negative_weights(self) -> bool:
        return bool((self._A.data < 0).any())

    def to_networkx(self) -> nx.DiGraph | nx.Graph:
        G = nx.from_scipy_sparse_array(self._A, create_using=nx.DiGraph if self._directed else nx.Graph)
        return nx.relabel_nodes(G, dict(enumerate(self.nodes)))

    def __repr__(self) -> str:
        return f"StaticGraph(n={self.n_nodes}, arcs={self.n_edges}, directed={self._directed})"
