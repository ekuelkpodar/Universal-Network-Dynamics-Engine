"""PM-092 Leontief input-output and PM-139 inoperability input-output."""

import numpy as np
import pytest

from unde.models import InoperabilityIO, Leontief


def coefficients():
    """A productive 4-sector economy (column sums < 1) with a cycle of dependencies."""
    return np.array([[0.10, 0.30, 0.00, 0.05],
                     [0.20, 0.05, 0.25, 0.10],
                     [0.00, 0.15, 0.10, 0.30],
                     [0.25, 0.00, 0.20, 0.05]])


def test_leontief_output_inverse_and_multiplier_rounds():
    A = coefficients()
    m = Leontief.from_coefficients(A)
    d = np.array([10.0, 5.0, 8.0, 2.0])
    Linv = np.linalg.inv(np.eye(4) - A)
    np.testing.assert_allclose(m.analytic("leontief_inverse"), Linv, rtol=1e-12)
    x = m.analytic("output", demand=d)
    np.testing.assert_allclose(x, Linv @ d, rtol=1e-12)
    np.testing.assert_allclose(x, A @ x + d, rtol=1e-12)  # supply = intermediate use + final demand
    np.testing.assert_allclose(m.analytic("output_multipliers"), Linv.sum(axis=0))
    res = m.simulate(m.initial_state(demand=d), n_iter=3, record=True)
    neumann = sum(np.linalg.matrix_power(A, k) @ d for k in range(4))
    np.testing.assert_allclose(res.states[3], neumann, rtol=1e-12)
    np.testing.assert_allclose(m.simulate(m.initial_state(demand=d)).final_state, x, rtol=1e-10)


def test_leontief_rejects_unproductive_economies():
    with pytest.raises(ValueError, match="productive"):
        Leontief.from_coefficients([[0.6, 0.5], [0.5, 0.6]])
    with pytest.raises(ValueError):
        Leontief.from_coefficients([[0.1, -0.2], [0.3, 0.1]])


def test_iim_solution_and_iteration():
    m = InoperabilityIO.from_leontief(Leontief.from_coefficients(coefficients()), [100.0, 80.0, 120.0, 60.0])
    c = np.array([0.1, 0.0, 0.0, 0.05])
    q = m.analytic("inoperability", perturbation=c)
    Astar = m.substrate.adjacency().toarray()
    np.testing.assert_allclose(q, Astar @ q + c, rtol=1e-12)
    assert np.all(q >= c) and np.all(q[1:3] > 0)  # the shock spreads to unshocked sectors
    np.testing.assert_allclose(m.simulate(m.initial_state(perturbation=c)).final_state, q, rtol=1e-10)
