"""Graph-generic sparse operators derived from a substrate's adjacency.

These are plain linear algebra on ``A`` (``A[i, j]`` = weight of ``i -> j``)
and carry no model semantics. Models choose which one they need.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .base import Substrate


def _A(sub_or_A, t=None) -> sparse.csr_array:
    if isinstance(sub_or_A, Substrate):
        return sub_or_A.adjacency(t)
    return sparse.csr_array(sub_or_A, dtype=float)


def laplacian(sub_or_A, convention: str = "diffusion", t: float | None = None) -> sparse.csr_array:
    """Weighted graph Laplacian.

    ``convention="diffusion"``: ``L = diag(out_strength) - A.T``. Column sums are
    zero, so ``dx/dt = -L x`` conserves ``sum(x)`` (mass flows along ``i -> j``
    at rate ``A[i, j] * x_i``).

    ``convention="consensus"``: ``L = diag(out_strength) - A``. Row sums are zero,
    so constant vectors are fixed points (``dx_i/dt = sum_j A[i,j] (x_j - x_i)``).

    The two coincide on undirected (symmetric) graphs. Self-loops cancel out
    in both conventions.
    """
    A = _A(sub_or_A, t)
    d = np.asarray(A.sum(axis=1)).ravel()
    D = sparse.diags_array(d, format="csr")
    if convention == "diffusion":
        L = D - A.T
    elif convention == "consensus":
        L = D - A
    else:
        raise ValueError(f"convention must be 'diffusion' or 'consensus', got {convention!r}")
    return sparse.csr_array(L)


def row_normalize(sub_or_A, t: float | None = None) -> tuple[sparse.csr_array, np.ndarray]:
    """Row-stochastic ``P = D_out^{-1} A`` and a boolean mask of dangling rows
    (zero out-strength), whose rows in ``P`` are left as zeros.

    Raises if any weight is negative (P would not be stochastic).
    """
    A = _A(sub_or_A, t)
    if (A.data < 0).any():
        raise ValueError("row_normalize needs non-negative weights")
    d = np.asarray(A.sum(axis=1)).ravel()
    dangling = d == 0
    inv = np.zeros_like(d)
    inv[~dangling] = 1.0 / d[~dangling]
    P = sparse.csr_array(sparse.diags_array(inv) @ A)
    return P, dangling
