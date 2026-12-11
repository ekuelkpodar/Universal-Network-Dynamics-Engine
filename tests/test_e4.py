"""E4 engine tests with toy vector fields and maps, independent of any model."""

import numpy as np
import pytest

from unde.engines import e4_ode as E4


def oscillator(t, x):
    return np.array([x[1], -x[0]])


def test_integrate_harmonic_oscillator_exact():
    t = np.linspace(0, 20, 401)
    exact = np.column_stack([np.cos(t), -np.sin(t)])
    run = E4.integrate(oscillator, [1.0, 0.0], t, rtol=1e-12, atol=1e-14)
    assert run.stop == "T" and run.x.shape == (401, 2)
    np.testing.assert_allclose(run.x, exact, rtol=0, atol=1e-9)
    # Global error is controlled by the tolerance passed through to the solver.
    errs = [np.abs(E4.integrate(oscillator, [1.0, 0.0], t, rtol=r, atol=r * 1e-3).x - exact).max()
            for r in (1e-6, 1e-9)]
    assert errs[1] < errs[0] / 100


def test_integrate_nonautonomous_and_other_method():
    # dx/dt = cos t  ->  x = sin t
    t = np.linspace(0, 5, 11)
    run = E4.integrate(lambda t, x: np.cos(t) * np.ones_like(x), [0.0], t, method="LSODA",
                       rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(run.x[:, 0], np.sin(t), atol=1e-8)


def test_terminal_event_stops_run():
    def half(t, x):
        return x[0] - 0.5
    half.terminal = True
    t = np.linspace(0, 5, 51)
    run = E4.integrate(lambda t, x: -x, [1.0], t, events=[half])
    assert run.stop == "event"
    np.testing.assert_allclose(run.t_events[0], [np.log(2)], rtol=1e-9)
    assert run.t[-1] <= np.log(2)


def test_finite_time_blowup_raises():
    with pytest.raises(E4.IntegrationError):
        E4.integrate(lambda t, x: x ** 2, [1.0], np.linspace(0, 2, 5))


def test_bad_times_rejected():
    with pytest.raises(ValueError):
        E4.integrate(oscillator, [1.0, 0.0], [0.0, 1.0, 0.5])


def test_iterate_map_records():
    run = E4.iterate_map(lambda x: 0.5 * x, [8.0], 7, record_every=3)
    np.testing.assert_array_equal(run.steps, [0, 3, 6, 7])
    np.testing.assert_allclose(run.x[:, 0], 8 * 0.5 ** run.steps)
    with pytest.raises(E4.IntegrationError):
        E4.iterate_map(lambda x: x + np.inf, [1.0], 3)


def test_jacobian_fd():
    g = lambda x: np.array([np.sin(x[0]) * x[1], x[0] ** 2 + np.exp(x[1])])  # noqa: E731
    x = np.array([0.3, -0.7])
    J = np.array([[np.cos(0.3) * -0.7, np.sin(0.3)], [0.6, np.exp(-0.7)]])
    np.testing.assert_allclose(E4.jacobian_fd(g, x), J, atol=1e-8)


def test_fixed_point_flow_damped_pendulum():
    c = 0.5
    g = lambda x: np.array([x[1], -np.sin(x[0]) - c * x[1]])  # noqa: E731
    down = E4.fixed_point(g, [0.2, 0.1])
    assert down.converged and np.allclose(down.x, 0, atol=1e-10)
    expect = np.roots([1, c, 1])
    np.testing.assert_allclose(np.sort_complex(down.eigenvalues), np.sort_complex(expect), atol=1e-6)
    assert np.all(down.growth_rates() < 0)
    up = E4.fixed_point(g, [3.0, 0.0])
    assert up.converged and np.isclose(up.x[0], np.pi)
    np.testing.assert_allclose(np.sort(up.eigenvalues.real), np.sort(np.roots([1, c, -1])), atol=1e-6)
    assert up.growth_rates().max() > 0


def test_fixed_point_map_logistic():
    r = 2.8
    fp = E4.fixed_point(lambda x: r * x * (1 - x), [0.5], kind="map",
                        jac=lambda x: np.array([[r * (1 - 2 * x[0])]]))
    assert fp.converged
    np.testing.assert_allclose(fp.x, [1 - 1 / r], atol=1e-12)
    np.testing.assert_allclose(fp.eigenvalues, [2 - r], atol=1e-12)
    np.testing.assert_allclose(fp.growth_rates(), [np.log(abs(2 - r))], atol=1e-12)


def test_map_lyapunov_linear_and_chaotic():
    A = np.diag([0.5, 1.5])
    lam = E4.map_lyapunov(lambda x: A @ x, lambda x, v: A @ v, [1.0, 1.0], [1.0, 1.0], 200)
    assert np.isclose(lam, np.log(1.5), atol=1e-2)
    # Restricted to the invariant subspace spanned by e1:
    lam1 = E4.map_lyapunov(lambda x: A @ x, lambda x, v: A @ v, [1.0, 0.0], [1.0, 0.0], 50)
    assert np.isclose(lam1, np.log(0.5), atol=1e-12)
    # 1 - 2x^2 is conjugate to the full tent map: exponent ln 2 (a.e. orbit).
    lam2 = E4.map_lyapunov(lambda x: 1 - 2 * x ** 2, lambda x, v: -4 * x * v, [0.1234], [1.0],
                           200_000, n_transient=100)
    assert abs(lam2 - np.log(2)) < 0.01
