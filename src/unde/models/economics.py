"""Input-output economics on engine E3: the Leontief model (PM-092) and the
inoperability input-output model (PM-139).

Network convention: arc ``i -> j`` with weight ``a_ij`` means sector ``j``
uses ``a_ij`` units of sector ``i``'s output per unit of its own output
(supplier -> buyer). Gross output then satisfies ``x = A x + d``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..engines import e3_linear as E3


def _productive(M: sparse.csr_array, who: str) -> None:
    if (M.data < 0).any():
        raise ValueError(f"{who} needs non-negative coefficients")
    rho = E3.spectral_radius(M)
    if not rho < 1:
        raise ValueError(f"{who} needs spectral radius < 1 (got {rho:.6g}): the economy is not productive")


def _vector(v, n: int, what: str) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.shape != (n,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{what} must be a finite vector of length {n}")
    return v


@implements("PM-092", engine="E3")
class Leontief(Model):
    """Leontief input-output model.

    Standard form (Leontief, "Quantitative input and output relations in the
    economic system of the United States", Rev. Econ. Stat. 18, 105 (1936),
    https://doi.org/10.2307/1927837): gross outputs ``x`` meet intermediate
    use plus final demand ``d``, ``x = A x + d``, so ``x = (I - A)^{-1} d``
    with the Leontief inverse ``L = (I - A)^{-1}``. The technical coefficients
    ``A[i, j] >= 0`` are the substrate's weights (supplier ``i`` -> buyer
    ``j``); the economy must be productive (spectral radius of ``A`` below 1,
    the Hawkins-Simon condition).

    ``simulate`` runs the multiplier rounds ``x_{k+1} = A x_k + d`` from
    ``x_0`` (the state), i.e. demand propagating upstream round by round;
    from ``x_0 = d`` round ``k`` is the Neumann partial sum ``sum_{m<=k+1} A^m d``.

    Analytic: ``"output"`` (needs ``demand``), ``"leontief_inverse"`` (dense),
    ``"output_multipliers"`` - column sums of ``L``: total output generated
    across the economy per unit of final demand for each sector.
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate):
        super().__init__(substrate)
        self.A = sparse.csr_array(substrate.adjacency())
        _productive(self.A, "Leontief")
        self.params = {}

    @classmethod
    def from_coefficients(cls, A) -> "Leontief":
        from ..substrates import StaticGraph

        return cls(StaticGraph.from_scipy(sparse.csr_array(np.asarray(A, dtype=float)), directed=True))

    def initial_state(self, *, demand) -> np.ndarray:
        """Round 0 of the multiplier process: output equal to final demand."""
        return _vector(demand, self.n, "demand").copy()

    def simulate(self, state0, *, demand=None, n_iter: int | None = None, tol: float = 1e-13,
                 max_iter: int = 100_000, record: bool = False) -> Result:
        """Multiplier rounds from ``state0`` (demand defaults to ``state0``)."""
        d = _vector(state0 if demand is None else demand, self.n, "demand")
        it = E3.iterate(self.A, state0, b=d, n_iter=n_iter, tol=tol, max_iter=max_iter, record=record)
        return Result(final_state=it.x, times=None if not record else np.arange(it.n_iter + 1),
                      states=it.trajectory, meta={"n_iter": it.n_iter, "converged": it.converged})

    def analytic(self, quantity: str, *, demand=None):
        if quantity == "output":
            if demand is None:
                raise ValueError("output needs demand")
            return E3.solve(self.A, _vector(demand, self.n, "demand"))
        if quantity in ("leontief_inverse", "output_multipliers"):
            if self.n > 3000:
                raise ValueError("the dense Leontief inverse is limited to N <= 3000")
            Linv = np.linalg.inv(np.eye(self.n) - self.A.toarray())
            return Linv if quantity == "leontief_inverse" else Linv.sum(axis=0)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


@implements("PM-139", engine="E3")
class InoperabilityIO(Model):
    """Inoperability input-output model (IIM).

    Standard form (Haimes & Jiang, "Leontief-based model of risk in complex
    interconnected infrastructures", J. Infrastruct. Syst. 7, 1 (2001),
    https://doi.org/10.1061/(asce)1076-0342(2001)7:1(1)): the inoperability
    ``q_i`` (fractional loss of sector ``i``'s planned output) satisfies
    ``q = A* q + c*``, so ``q = (I - A*)^{-1} c*``, with the interdependency
    matrix ``A*`` as the substrate's weights and the perturbation ``c*``.

    From a Leontief economy with planned outputs ``x_hat``
    (:meth:`from_leontief`): ``A* = diag(x_hat)^{-1} A diag(x_hat)`` and
    ``c* = diag(x_hat)^{-1} (demand reduction)``; then ``q`` is the Leontief
    output loss divided by ``x_hat`` (workbook: PM-139 derived from PM-092).

    Values of ``q`` above 1 mean the linear model has left its range (a
    sector cannot lose more than all its output); they are returned as is.

    ``simulate`` iterates ``q_{k+1} = A* q_k + c*`` from the state.
    Analytic: ``"inoperability"`` (needs ``perturbation``).
    """

    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate):
        super().__init__(substrate)
        self.A = sparse.csr_array(substrate.adjacency())
        _productive(self.A, "the IIM")
        self.params = {}

    @classmethod
    def from_leontief(cls, leontief: Leontief, planned_output) -> "InoperabilityIO":
        from ..substrates import StaticGraph

        x = _vector(planned_output, leontief.n, "planned_output")
        if np.any(x <= 0):
            raise ValueError("planned outputs must be positive")
        Astar = sparse.csr_array(sparse.diags_array(1 / x) @ leontief.A @ sparse.diags_array(x))
        return cls(StaticGraph.from_scipy(Astar, directed=True))

    def initial_state(self, *, perturbation) -> np.ndarray:
        return _vector(perturbation, self.n, "perturbation").copy()

    def simulate(self, state0, *, perturbation=None, n_iter: int | None = None, tol: float = 1e-13,
                 max_iter: int = 100_000, record: bool = False) -> Result:
        c = _vector(state0 if perturbation is None else perturbation, self.n, "perturbation")
        it = E3.iterate(self.A, state0, b=c, n_iter=n_iter, tol=tol, max_iter=max_iter, record=record)
        return Result(final_state=it.x, times=None if not record else np.arange(it.n_iter + 1),
                      states=it.trajectory, meta={"n_iter": it.n_iter, "converged": it.converged})

    def analytic(self, quantity: str, *, perturbation=None):
        if quantity == "inoperability":
            if perturbation is None:
                raise ValueError("inoperability needs perturbation")
            return E3.solve(self.A, _vector(perturbation, self.n, "perturbation"))
        raise ValueError(f"unknown analytic quantity {quantity!r}")
