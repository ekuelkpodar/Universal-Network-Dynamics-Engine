"""PM-058 Kuramoto, PM-117 swing equation and PM-060 coupled map lattice on E4."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse, stats

from unde.engines import e4_ode as E4
from unde.models import ActiveRotators, CoupledMapLattice, Kuramoto, SwingEquation
from unde.models.synchronization import order_parameter
from unde.substrates import StaticGraph


def complete(n):
    return StaticGraph(sparse.csr_array(np.ones((n, n)) - np.eye(n)), directed=False)


def ring(n):
    return StaticGraph.from_networkx(nx.cycle_graph(n))


def weighted_digraph(seed=0, n=9, p=0.4):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < p) * rng.uniform(0.5, 2.0, (n, n))
    np.fill_diagonal(A, 0)
    return StaticGraph(sparse.csr_array(A), directed=True), A


# =========================================================================== Kuramoto
@pytest.mark.parametrize("normalization", ["n", "degree", "none"])
def test_kuramoto_rhs_matches_brute_force(normalization):
    g, A = weighted_digraph(3)
    n = A.shape[0]
    rng = np.random.default_rng(0)
    omega, theta, K, alpha = rng.normal(size=n), rng.uniform(0, 2 * np.pi, n), 1.7, 0.3
    m = Kuramoto(g, omega=omega, K=K, alpha=alpha, normalization=normalization)
    s_in = A.sum(axis=0)
    w = {"n": np.full(n, 1 / n), "none": np.ones(n),
         "degree": np.where(s_in > 0, 1 / np.where(s_in > 0, s_in, 1), 0)}[normalization]
    expect = np.array([omega[i] + K * w[i] * sum(A[j, i] * np.sin(theta[j] - theta[i] - alpha) for j in range(n))
                       for i in range(n)])
    np.testing.assert_allclose(m.rhs(0, theta), expect, atol=1e-12)
    np.testing.assert_allclose(m.jacobian(theta).toarray(), E4.jacobian_fd(lambda x: m.rhs(0, x), theta),
                               atol=1e-7)


@pytest.mark.parametrize("alpha", [0.0, 0.4])
def test_kuramoto_two_oscillators_lock_with_sakaguchi_shift(alpha):
    """N = 2, K/N: phi = theta_1 - theta_2 obeys phi' = dw - K cos(alpha) sin(phi).
    Locks iff |dw| <= K cos(alpha), at phi* = arcsin(dw / (K cos alpha)),
    with common frequency mean(omega) - (K/2) sin(alpha) cos(phi*)."""
    g = complete(2)
    K, omega = 1.0, np.array([0.7, 0.3])
    dw = omega[0] - omega[1]
    m = Kuramoto(g, omega=omega, K=K, alpha=alpha)
    res = m.simulate([0.0, 0.0], times=np.linspace(0, 200, 2001))
    phi_star = np.arcsin(dw / (K * np.cos(alpha)))
    th = res.states
    assert np.isclose(th[-1, 0] - th[-1, 1], phi_star, atol=1e-7)
    Omega = (th[-1] - th[-2]) / (res.times[-1] - res.times[-2])
    np.testing.assert_allclose(Omega, omega.mean() - K / 2 * np.sin(alpha) * np.cos(phi_star), atol=1e-7)


@pytest.mark.parametrize("alpha", [0.0, 0.4])
def test_kuramoto_two_oscillators_beat_period(alpha):
    """Unlocked (|dw| > K cos alpha): phi advances by 2 pi every 2 pi / sqrt(dw^2 - K^2 cos^2 alpha)."""
    K, omega = 1.0, np.array([1.5, 0.3])
    dw = omega[0] - omega[1]
    m = Kuramoto(complete(2), omega=omega, K=K, alpha=alpha)
    t = np.linspace(0, 60, 600_001)
    res = m.simulate([0.0, 0.0], times=t, rtol=1e-11, atol=1e-13)
    phi = res.states[:, 0] - res.states[:, 1]
    assert np.all(np.diff(phi) > 0)
    period = 2 * np.pi / np.sqrt(dw ** 2 - (K * np.cos(alpha)) ** 2)
    crossings = np.interp(2 * np.pi * np.arange(1, 5), phi, t)
    np.testing.assert_allclose(np.diff(np.concatenate([[0], crossings])), period, rtol=1e-6)


def test_identical_oscillators_synchronise():
    m = Kuramoto(complete(20), omega=0.8, K=1.0)
    res = m.simulate(m.initial_state(rng=5), times=np.linspace(0, 100, 101))
    assert res["r"][-1] > 1 - 1e-8
    assert res["r"][0] < 0.6
    assert m.initial_state(phases=np.zeros(20)).shape == (20,)


def test_kuramoto_analytic_lorentzian_closed_forms():
    """Ott & Antonsen (2008): Lorentzian width gamma -> K_c = 2 gamma, r = sqrt(1 - 2 gamma / K)."""
    gamma = 0.5
    lor = lambda w: stats.cauchy.pdf(w, scale=gamma)  # noqa: E731
    g = complete(3)
    assert np.isclose(Kuramoto(g, omega=0, K=1).analytic("critical_coupling", density_at_center=lor(0)), 2 * gamma)
    for K in (1.2, 2.0, 5.0):
        r = Kuramoto(g, omega=0, K=K).analytic("steady_order_parameter", density=lor)
        assert np.isclose(r, np.sqrt(1 - 2 * gamma / K), atol=1e-10)
    assert Kuramoto(g, omega=0, K=0.9).analytic("steady_order_parameter", density=lor) == 0.0
    with pytest.raises(ValueError):
        Kuramoto(g, omega=0, K=2, alpha=0.1).analytic("steady_order_parameter", density=lor)


def _gaussian_population(N, sigma=1.0):
    """Deterministic quantiles of N(0, sigma^2): no sampling noise in g."""
    return stats.norm.ppf((np.arange(N) + 0.5) / N) * sigma, (lambda w: stats.norm.pdf(w, scale=sigma))


@pytest.mark.parametrize("K", [2.0, 3.0])
def test_kuramoto_steady_state_matches_self_consistency(K):
    """Complete graph, N = 200, Gaussian frequencies: the time-averaged r
    matches Kuramoto's self-consistency equation (measured gap ~1e-3)."""
    N = 200
    omega, dens = _gaussian_population(N)
    m = Kuramoto(complete(N), omega=omega, K=K)
    res = m.simulate(m.initial_state(rng=1), times=np.linspace(0, 200, 2001), rtol=1e-7, atol=1e-9)
    r_bar = res["r"][1000:].mean()
    assert abs(r_bar - m.analytic("steady_order_parameter", density=dens)) < 0.01


def test_kuramoto_incoherent_below_threshold():
    N = 200
    omega, dens = _gaussian_population(N)
    Kc = Kuramoto(complete(2), omega=0, K=1).analytic("critical_coupling", density_at_center=dens(0))
    assert np.isclose(Kc, np.sqrt(8 / np.pi))
    m = Kuramoto(complete(N), omega=omega, K=0.6 * Kc)
    res = m.simulate(m.initial_state(rng=2), times=np.linspace(0, 200, 2001), rtol=1e-7, atol=1e-9)
    # Incoherent state: r is O(1/sqrt(N)), far below the synchronised branch.
    assert res["r"][1000:].mean() < 4 / np.sqrt(N)


@pytest.mark.slow
def test_kuramoto_self_consistency_larger_n():
    N, K = 500, 2.0
    omega, dens = _gaussian_population(N)
    m = Kuramoto(complete(N), omega=omega, K=K)
    res = m.simulate(m.initial_state(rng=1), times=np.linspace(0, 200, 2001), rtol=1e-7, atol=1e-9)
    assert abs(res["r"][1000:].mean() - m.analytic("steady_order_parameter", density=dens)) < 0.005


def test_order_parameter():
    assert np.isclose(abs(order_parameter(np.zeros(5))), 1)
    assert np.isclose(abs(order_parameter(np.linspace(0, 2 * np.pi, 8, endpoint=False))), 0, atol=1e-15)


def test_kuramoto_validation():
    with pytest.raises(ValueError):
        Kuramoto(complete(3), omega=[1, 2], K=1)
    with pytest.raises(ValueError):
        Kuramoto(complete(3), omega=0, K=1, normalization="sqrt")
    with pytest.raises(ValueError):
        Kuramoto(complete(3), omega=0, K=1).initial_state()


# =========================================================================== swing
def test_swing_rhs_and_jacobian():
    g, A = weighted_digraph(4, n=6)
    rng = np.random.default_rng(1)
    P, M, D = rng.normal(size=6), rng.uniform(0.5, 2, 6), rng.uniform(0.1, 1, 6)
    m = SwingEquation(g, P=P, K=1.3, M=M, D=D)
    x = rng.normal(size=12)
    th, nu = x[:6], x[6:]
    coup = np.array([sum(A[j, i] * np.sin(th[j] - th[i]) for j in range(6)) for i in range(6)])
    np.testing.assert_allclose(m.rhs(0, x), np.concatenate([nu, (P - D * nu + 1.3 * coup) / M]), atol=1e-12)
    np.testing.assert_allclose(m.jacobian(x).toarray(), E4.jacobian_fd(lambda y: m.rhs(0, y), x), atol=1e-7)


def test_swing_two_node_synchronous_state_and_eigenvalues():
    """Generator P0 and consumer -P0 on one line: sin(theta_1 - theta_2) = P0 / K.
    Relative mode: M phi'' + D phi' + 2 K cos(phi*) phi = 0; common mode: eigenvalues 0, -D/M."""
    P0, K, M, D = 0.6, 1.0, 2.0, 0.5
    m = SwingEquation(StaticGraph.from_edges(2, [(0, 1)], directed=False), P=[P0, -P0], K=K, M=M, D=D)
    fp = m.analytic("synchronous_state", theta_guess=[0.3, 0.0])
    phi = fp.x[0] - fp.x[1]
    assert np.isclose(phi, np.arcsin(P0 / K), atol=1e-10) and np.allclose(fp.x[2:], 0, atol=1e-10)
    expect = np.concatenate([np.roots([M, D, 2 * K * np.cos(phi)]), [0.0, -D / M]])
    np.testing.assert_allclose(np.sort_complex(fp.eigenvalues), np.sort_complex(expect), atol=1e-8)
    # Overloaded line: no synchronous state.
    with pytest.raises(ValueError):
        SwingEquation(StaticGraph.from_edges(2, [(0, 1)], directed=False), P=[1.5, -1.5], K=1.0).analytic(
            "synchronous_state", theta_guess=[0.3, 0.0])


def test_swing_relaxes_to_synchronous_state():
    g = ring(6)
    P = np.array([1.0, -0.5, 0.5, -1.0, 0.4, -0.4])
    m = SwingEquation(g, P=P, K=3.0, M=1.0, D=0.8)
    res = m.simulate(m.initial_state(theta=np.zeros(6)), times=np.linspace(0, 80, 81))
    assert np.abs(res.final_state[6:]).max() < 1e-6
    fp = m.analytic("synchronous_state", theta_guess=res.final_state[:6])
    diff = res.final_state[:6] - fp.x[:6]
    assert np.ptp(diff) < 1e-6  # same state up to a global phase
    nonzero = np.sort(fp.growth_rates())[::-1][1:]  # drop the neutral phase-shift mode
    assert np.all(nonzero < 0)


def test_swing_validation():
    with pytest.raises(ValueError):
        SwingEquation(ring(3), P=0, K=1, M=0)
    with pytest.raises(ValueError):
        SwingEquation(ring(3), P=0, K=1, D=[1, 2, 3]).kuramoto_limit()


# =========================================================================== CML
def test_cml_ring_matches_kaneko_form():
    n, eps, a = 7, 0.3, 1.8
    m = CoupledMapLattice(ring(n), epsilon=eps, a=a)
    x = np.random.default_rng(0).uniform(-1, 1, n)
    f = 1 - a * x ** 2
    np.testing.assert_allclose(m.step(x), (1 - eps) * f + eps / 2 * (np.roll(f, 1) + np.roll(f, -1)), atol=1e-15)
    v = np.random.default_rng(1).normal(size=n)
    np.testing.assert_allclose(m.jvp(x, v), E4.jacobian_fd(m.step, x) @ v, atol=1e-8)


def test_cml_uncoupled_maps_are_independent():
    m = CoupledMapLattice(ring(5), epsilon=0.0, a=1.7)
    x0 = m.initial_state(rng=3)
    res = m.simulate(x0, n_steps=30)
    x = x0.copy()
    for _ in range(30):
        x = 1 - 1.7 * x ** 2
    np.testing.assert_allclose(res.final_state, x, atol=1e-12)


def test_cml_transverse_exponents_ring_formula():
    """Ring of N, a = 2: exponents ln 2 + ln|1 - eps (1 - cos(2 pi k / N))|, k = 1..N-1."""
    for n, eps in [(4, 0.6), (4, 0.4), (7, 0.9)]:
        m = CoupledMapLattice(ring(n), epsilon=eps, a=2.0)
        k = np.arange(1, n)
        expect = np.sort(np.log(2) + np.log(np.abs(1 - eps * (1 - np.cos(2 * np.pi * k / n)))))
        np.testing.assert_allclose(m.analytic("transverse_exponents"), expect, atol=1e-12)
    with pytest.raises(ValueError):
        CoupledMapLattice(ring(4), epsilon=0.5, a=1.9).analytic("transverse_exponents")


def test_cml_synchrony_stability_threshold():
    """Ring of 4, a = 2: synchrony is stable iff 1/2 < eps < 3/4. Inside, the
    tangent exponent transverse to synchrony equals the largest analytic one
    and perturbations die; outside, they grow to O(1)."""
    n = 4
    s0 = 0.1234
    pert = 1e-9 * np.array([1.0, -1.0, 0.5, -0.5])
    for eps, stable in [(0.6, True), (0.7, True), (0.4, False), (0.8, False)]:
        m = CoupledMapLattice(ring(n), epsilon=eps, a=2.0)
        top = m.analytic("transverse_exponents")[-1]
        assert (top < 0) == stable
        res = m.simulate(s0 + pert, n_steps=3000, record_every=100)
        if stable:
            assert res["spread"][-1] < 1e-12
            lam = m.lyapunov(np.full(n, s0), np.array([1.0, -1.0, 0.5, -0.5]), n_steps=100_000, n_transient=100)
            assert abs(lam - top) < 0.01
        else:
            assert res["spread"][-1] > 1e-2


def test_cml_custom_map_and_validation():
    m = CoupledMapLattice(ring(3), epsilon=0.2, local_map=np.tanh, local_derivative=lambda x: 1 - np.tanh(x) ** 2)
    assert m.simulate(np.array([0.1, 0.2, 0.3]), n_steps=5).final_state.shape == (3,)
    with pytest.raises(ValueError):
        CoupledMapLattice(ring(3), epsilon=0.2)
    with pytest.raises(ValueError):
        CoupledMapLattice(ring(3), epsilon=1.2, a=2)
    with pytest.raises(ValueError):
        CoupledMapLattice(StaticGraph.from_edges(3, [(0, 1), (1, 2)], directed=True), epsilon=0.2, a=2)


# =========================================================================== active rotators
def empty(n):
    return StaticGraph(sparse.csr_array((n, n)), directed=False)


def test_active_rotators_drift_and_noise_free_limit():
    g, A = weighted_digraph(6, n=7)
    rng = np.random.default_rng(0)
    omega, phi = rng.normal(1, 0.2, 7), rng.uniform(0, 2 * np.pi, 7)
    m = ActiveRotators(g, a=0.7, K=1.4, D=0.3, omega=omega, normalization="none")
    coup = np.array([sum(A[j, i] * np.sin(phi[j] - phi[i]) for j in range(7)) for i in range(7)])
    np.testing.assert_allclose(m.drift(0, phi), omega - 0.7 * np.sin(phi) + 1.4 * coup, atol=1e-12)
    # D = 0: Euler-Maruyama is explicit Euler, first order in dt against the ODE solution.
    m0 = ActiveRotators(g, a=0.7, K=1.4, D=0.0, omega=omega, normalization="none")
    t = np.array([0.0, 5.0])
    exact = E4.integrate(m0.drift, phi, t, rtol=1e-12, atol=1e-12).x[-1]
    errs = [np.abs(m0.simulate(phi, times=t, dt=dt, rng=0).final_state - exact).max() for dt in (0.01, 0.005)]
    assert 1.8 < errs[0] / errs[1] < 2.2


@pytest.mark.parametrize("a,D", [(1.2, 0.3), (0.8, 0.2), (1.0, 0.5)])
def test_uncoupled_rotator_mean_frequency_matches_tilted_potential(a, D):
    """Excitable (a > omega: noise-induced firing), oscillatory and
    saddle-node cases: ensemble mean rotation rate over t in [20, 220] vs the
    exact drift of the tilted periodic potential (measured |z| < 1.6 at dt = 0.02)."""
    n = 2000
    m = ActiveRotators(empty(n), a=a, K=0.0, D=D)
    res = m.simulate(m.initial_state(rng=1), times=np.array([0.0, 20.0, 220.0]), dt=0.02, rng=2)
    f = (res.states[2] - res.states[1]) / 200
    assert abs(f.mean() - m.analytic("mean_frequency")) < 4 * f.std(ddof=1) / np.sqrt(n)


def test_rotator_analytic_noise_free_limits():
    for a in (0.6, 0.8):
        m = ActiveRotators(empty(1), a=a, K=0, D=0.0)
        v = np.sqrt(1 - a * a)
        assert np.isclose(m.analytic("noise_free_period"), 2 * np.pi / v)
        assert np.isclose(m.analytic("mean_frequency"), v)
        # The noisy formula tends to the noise-free rate as D -> 0.
        assert abs(ActiveRotators(empty(1), a=a, K=0, D=0.01).analytic("mean_frequency") - v) < 2e-3
    excitable = ActiveRotators(empty(1), a=1.3, K=0, D=0.0)
    assert excitable.analytic("noise_free_period") == np.inf and excitable.analytic("mean_frequency") == 0.0


def test_noisy_kuramoto_order_parameter_matches_sakaguchi():
    """a = 0, identical omega, K/N on K_400, D = 0.5: K_c = 2D = 1. At K = 2,
    r solves r = I1(Kr/D)/I0(Kr/D) (measured 0.8316 vs 0.8315); at K = 0.6 the
    state is incoherent (r = O(N^-1/2))."""
    N, D = 400, 0.5
    for K in (2.0, 0.6):
        m = ActiveRotators(complete(N), a=0.0, K=K, D=D)
        assert m.analytic("critical_coupling") == 2 * D
        res = m.simulate(m.initial_state(rng=3), times=np.linspace(0, 150, 301), dt=0.01, rng=4)
        r_bar = res["r"][100:].mean()
        r_th = m.analytic("steady_order_parameter")
        if K > 2 * D:
            assert abs(r_bar - r_th) < 0.02
            assert np.isclose(r_th, stats_i1_over_i0(K * r_th / D), atol=1e-12)
        else:
            assert r_th == 0.0 and r_bar < 4 / np.sqrt(N)


def stats_i1_over_i0(x):
    from scipy.special import i0, i1
    return i1(x) / i0(x)


def test_active_rotators_validation():
    with pytest.raises(ValueError):
        ActiveRotators(empty(3), a=-1, K=1, D=0.1)
    with pytest.raises(ValueError):
        ActiveRotators(empty(3), a=0.5, K=1, D=0.1).analytic("critical_coupling")
    with pytest.raises(ValueError):
        ActiveRotators(empty(3), a=0.5, K=1, D=0.1, omega=[1, 2, 3]).analytic("mean_frequency")
    with pytest.raises(TypeError):
        m = ActiveRotators(empty(3), a=0.5, K=1, D=0.1)
        m.simulate(np.zeros(3), times=[0, 1], dt=0.1, rng=None)
