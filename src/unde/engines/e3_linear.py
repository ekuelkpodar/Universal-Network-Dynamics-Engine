"""E3 Linear operator.

Sparse linear dynamics, with no model semantics:

* :func:`iterate` - fixed-point / power iteration ``x <- M x + b``;
* :func:`solve` - linear solve of ``(I - alpha M) x = b``;
* :func:`propagate` - continuous-time ``x(t) = expm(t G) x0`` via
  ``scipy.sparse.linalg.expm_multiply`` (no time-stepping error);
* :func:`stationary_distribution` - the left fixed vector of a row-stochastic matrix;
* :func:`spectral_radius`;
* :func:`sample_chain` - sample paths of the Markov chain whose distribution
  :func:`iterate` propagates (many walkers at once).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as spla


def _csr(M) -> sparse.csr_array:
    if isinstance(M, spla.LinearOperator):
        raise TypeError("pass an explicit sparse or dense matrix")
    return sparse.csr_array(M, dtype=float)


@dataclass
class IterationResult:
    x: np.ndarray
    n_iter: int
    converged: bool
    residual: float               # max-norm of the last change
    trajectory: np.ndarray | None  # (n_iter+1, n) if recorded


def iterate(M, x0, *, b=None, max_iter: int = 100_000, tol: float = 1e-12,
            record: bool = False, n_iter: int | None = None) -> IterationResult:
    """Iterate ``x_{k+1} = M x_k + b``.

    With ``n_iter`` set, runs exactly that many steps (``converged`` reports
    whether the last change was below ``tol``). Otherwise stops when
    ``max|x_{k+1} - x_k| <= tol * max(1, max|x_k|)`` or at ``max_iter``.
    """
    M = _csr(M)
    x = np.asarray(x0, dtype=float).copy()
    if M.shape != (x.size, x.size):
        raise ValueError(f"M has shape {M.shape}, x0 has length {x.size}")
    b = None if b is None else np.asarray(b, dtype=float)
    traj = [x.copy()] if record else None
    limit = n_iter if n_iter is not None else max_iter
    res = np.inf
    k = 0
    for k in range(1, limit + 1):
        x_new = M @ x
        if b is not None:
            x_new = x_new + b
        res = float(np.max(np.abs(x_new - x))) if x.size else 0.0
        scale = max(1.0, float(np.max(np.abs(x)))) if x.size else 1.0
        x = x_new
        if record:
            traj.append(x.copy())
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"iteration diverged at step {k}")
        if n_iter is None and res <= tol * scale:
            break
    else:
        k = limit
    scale = max(1.0, float(np.max(np.abs(x)))) if x.size else 1.0
    return IterationResult(x=x, n_iter=k, converged=bool(res <= tol * scale),
                           residual=res, trajectory=np.asarray(traj) if record else None)


def solve(M, b, *, alpha: float = 1.0) -> np.ndarray:
    """Solve ``(I - alpha M) x = b`` with a sparse direct (LU) solver."""
    M = _csr(M)
    n = M.shape[0]
    I = sparse.identity(n, format="csc")
    K = sparse.csc_array(I - alpha * M)
    b = np.asarray(b, dtype=float)
    x = spla.spsolve(K, b)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError("(I - alpha M) is singular")
    return np.asarray(x)


def propagate(G, x0, times) -> np.ndarray:
    """``x(t) = expm(t G) x0`` for each ``t`` in ``times``; shape ``(len(times), n)``.

    Real unless ``G`` or ``x0`` is complex (e.g. ``G = -i H`` for unitary evolution)."""
    G = sparse.csc_array(G)
    x0 = np.asarray(x0)
    dtype = np.result_type(G.dtype, x0.dtype, float)
    G, x0 = sparse.csc_array(G, dtype=dtype), x0.astype(dtype)
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or np.any(times < 0):
        raise ValueError("times must be a 1-D array of non-negative values")
    order = np.argsort(times, kind="stable")
    out = np.empty((times.size, x0.size), dtype=dtype)
    x, t_prev = x0, 0.0
    for idx in order:
        dt = times[idx] - t_prev
        if dt > 0:
            x = spla.expm_multiply(dt * G, x)
        out[idx] = x
        t_prev = times[idx]
    return out


def stationary_distribution(P) -> np.ndarray:
    """``pi`` with ``pi P = pi``, ``sum(pi) = 1`` for a row-stochastic ``P``.

    Solves ``(I - P.T) pi = 0`` with one equation replaced by the
    normalisation. ``pi`` is unique exactly when ``P`` has a single closed
    communicating class; this is checked structurally (strongly connected
    components) and ``LinAlgError`` is raised otherwise.
    """
    P = _csr(P)
    n = P.shape[0]
    rs = np.asarray(P.sum(axis=1)).ravel()
    if not np.allclose(rs, 1.0, atol=1e-10) or (P.data < 0).any():
        raise ValueError("P must be row-stochastic (non-negative, rows summing to 1)")
    n_closed = closed_class_count(P)
    if n_closed != 1:
        raise np.linalg.LinAlgError(f"stationary distribution is not unique ({n_closed} closed classes)")
    K = sparse.lil_array(sparse.identity(n) - P.T)
    K[0, :] = np.ones(n)
    rhs = np.zeros(n)
    rhs[0] = 1.0
    with np.errstate(all="raise"):
        try:
            pi = spla.spsolve(sparse.csc_array(K), rhs)
        except (FloatingPointError, RuntimeError) as e:
            raise np.linalg.LinAlgError("stationary distribution is not unique") from e
    if not np.all(np.isfinite(pi)) or not np.allclose((P.T @ pi), pi, atol=1e-9):
        raise np.linalg.LinAlgError("stationary distribution is not unique")
    return np.asarray(pi)


def closed_class_count(M) -> int:
    """Number of closed strongly connected classes of the directed graph of ``M != 0``."""
    M = _csr(M)
    M.eliminate_zeros()
    k, labels = csgraph.connected_components(M, directed=True, connection="strong")
    coo = M.tocoo()
    leaves = labels[coo.row] != labels[coo.col]
    has_exit = np.zeros(k, dtype=bool)
    has_exit[labels[coo.row[leaves]]] = True
    return int((~has_exit).sum())


def spectral_radius(M) -> float:
    """Largest absolute eigenvalue of ``M``."""
    M = _csr(M)
    n = M.shape[0]
    if n <= 500:
        return float(np.max(np.abs(np.linalg.eigvals(M.toarray()))))
    if (M != M.T).nnz == 0:
        return float(np.max(np.abs(spla.eigsh(M, k=1, which="LM", return_eigenvectors=False))))
    return float(np.max(np.abs(spla.eigs(M, k=1, which="LM", return_eigenvectors=False))))


def sample_chain(P, start, n_steps: int, rng) -> np.ndarray:
    """Sample paths of the Markov chain with row-stochastic sparse ``P``.

    ``start`` holds the walkers' initial states; returns ``(n_steps + 1, W)``
    positions. All walkers move together each step: walker ``w`` at ``i``
    moves to ``j`` with probability ``P[i, j]`` (inverse-CDF on the CSR row).
    """
    from ..core.rng import as_generator

    gen = as_generator(rng)
    P = _csr(P)
    P.sort_indices()
    n = P.shape[0]
    rs = np.asarray(P.sum(axis=1)).ravel()
    if (P.data < 0).any() or not np.allclose(rs, 1.0, atol=1e-10):
        raise ValueError("P must be row-stochastic (non-negative, rows summing to 1)")
    pos = np.asarray(start, dtype=np.int64).ravel().copy()
    if pos.size and (pos.min() < 0 or pos.max() >= n):
        raise ValueError(f"start states must lie in 0..{n - 1}")
    if int(n_steps) != n_steps or n_steps < 0:
        raise ValueError("n_steps must be a non-negative integer")
    # cumulative row sums, rescaled per row so each row ends at exactly 1
    cum = np.cumsum(P.data)
    row_start = np.concatenate([[0.0], cum])[P.indptr[:-1]]
    rel = (cum - np.repeat(row_start, np.diff(P.indptr))) / np.repeat(rs, np.diff(P.indptr))
    out = np.empty((int(n_steps) + 1, pos.size), dtype=np.int64)
    out[0] = pos
    for t in range(1, int(n_steps) + 1):
        lo, hi = P.indptr[pos], P.indptr[pos + 1]
        u = gen.random(pos.size)
        # first k in [lo, hi) with rel[k] > u, found by a vectorised binary search
        a, b = lo.copy(), hi - 1
        while True:
            active = a < b
            if not active.any():
                break
            mid = (a + b) // 2
            go_right = active & (rel[mid] <= u)
            a = np.where(go_right, mid + 1, a)
            b = np.where(active & ~go_right, mid, b)
        pos = P.indices[a]
        out[t] = pos
    return out
