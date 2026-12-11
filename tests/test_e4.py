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


# =========================================================================== SDEs
def test_step_sizes_divide_intervals():
    h = E4.step_sizes([0.0, 1.0, 1.25], 0.3)
    np.testing.assert_allclose(h, [0.25] * 4 + [0.25])
    assert E4.step_sizes([0.0, 1.0], 0.5).size == 2  # exact multiple: no extra step


def test_sde_ornstein_uhlenbeck_moments():
    """dX = -theta X dt + sigma dW, 20000 independent copies. Euler-Maruyama's
    own variance recursion v' = (1 - theta h)^2 v + sigma^2 h holds exactly in
    law; the continuum variance sigma^2/(2 theta)(1 - e^{-2 theta t}) is
    approached as h -> 0."""
    theta, sigma, x0, n = 1.5, 0.8, 2.0, 20_000
    T = np.array([0.0, 0.5, 2.0])
    for h, check_continuum in ((0.1, False), (0.002, True)):
        run = E4.integrate_sde(lambda t, x: -theta * x, sigma, np.full(n, x0), T, dt=h, rng=1)
        for j in (1, 2):
            steps = int(round(T[j] / h))
            m, v = x0 * (1 - theta * h) ** steps, 0.0
            for _ in range(steps):
                v = (1 - theta * h) ** 2 * v + sigma ** 2 * h
            xs = run.x[j]
            assert abs(xs.mean() - m) < 4 * np.sqrt(v / n)
            assert abs(xs.var(ddof=1) - v) < 4 * v * np.sqrt(2 / (n - 1))
            if check_continuum:
                vc = sigma ** 2 / (2 * theta) * (1 - np.exp(-2 * theta * T[j]))
                assert abs(v - vc) < 0.01 * vc


def test_sde_strong_orders_on_geometric_brownian_motion():
    """dX = mu X dt + s X dW has X_T = x0 exp((mu - s^2/2) T + s W_T).
    On shared Brownian paths, E|X_T - exact| falls like h^{1/2} (Euler-Maruyama)
    and like h (Milstein)."""
    mu, s, x0, T, n = 0.5, 0.8, 1.0, 1.0, 4000
    rng = np.random.default_rng(2)
    fine = 2 ** -11
    dW = rng.normal(0, np.sqrt(fine), (int(T / fine), n))
    exact = x0 * np.exp((mu - s ** 2 / 2) * T + s * dW.sum(axis=0))
    errs = {"euler": [], "milstein": []}
    hs = [2 ** -k for k in (4, 5, 6, 7, 8)]
    for h in hs:
        r = int(round(h / fine))
        inc = dW.reshape(-1, r, n).sum(axis=1)
        for method in errs:
            run = E4.integrate_sde(lambda t, x: mu * x, lambda t, x: s * x, np.full(n, x0), [0.0, T], dt=h,
                                   method=method, increments=inc, diffusion_derivative=lambda t, x: np.full(n, s))
            errs[method].append(np.abs(run.x[-1] - exact).mean())
    slope = {k: np.polyfit(np.log(hs), np.log(v), 1)[0] for k, v in errs.items()}
    assert abs(slope["euler"] - 0.5) < 0.15, slope
    assert abs(slope["milstein"] - 1.0) < 0.15, slope


def test_sde_weak_mean_of_gbm_is_exact_recursion():
    """E[X_n] under Euler-Maruyama is exactly x0 (1 + mu h)^n for GBM."""
    mu, s, n, h = 0.4, 0.5, 40_000, 0.05
    run = E4.integrate_sde(lambda t, x: mu * x, lambda t, x: s * x, np.ones(n), [0.0, 1.0], dt=h, rng=3)
    m = (1 + mu * h) ** 20
    v = ((1 + mu * h) ** 2 + s ** 2 * h) ** 20 - m ** 2
    assert abs(run.x[-1].mean() - m) < 4 * np.sqrt(v / n)


def test_sde_zero_noise_is_euler_ode():
    run = E4.integrate_sde(lambda t, x: -x, 0.0, [1.0], [0.0, 1.0], dt=1e-4, rng=0)
    assert abs(run.x[-1, 0] - np.exp(-1)) < 1e-4


def test_sde_validation():
    with pytest.raises(TypeError):
        E4.integrate_sde(lambda t, x: -x, 1.0, [1.0], [0.0, 1.0], dt=0.1)  # no rng
    with pytest.raises(ValueError):
        E4.integrate_sde(lambda t, x: -x, 1.0, [1.0], [0.0, 1.0], dt=0.1, increments=np.zeros((3, 1)))
    with pytest.raises(ValueError):
        E4.integrate_sde(lambda t, x: -x, lambda t, x: x, [1.0], [0.0, 1.0], dt=0.1, rng=0, method="milstein")
    with pytest.raises(E4.IntegrationError):
        E4.integrate_sde(lambda t, x: x ** 3, 0.0, [10.0], [0.0, 1.0], dt=0.1, rng=0)
