"""PM-094 Hawkes process and PM-146 HawkesN."""

import networkx as nx
import numpy as np
import pytest
from scipy import stats

from unde.core import Capability, Model, spawn
from unde.core.events import EventHistory
from unde.core.kernels import ExponentialKernel, PowerLawKernel
from unde.models import Hawkes, HawkesN
from unde.substrates import StaticGraph

MU, ALPHA, BETA = 0.5, 0.6, 2.0


def uni(kernel=None, mu=MU, alpha=ALPHA):
    return Hawkes.univariate(mu=mu, alpha=alpha, kernel=kernel or ExponentialKernel(BETA))


def small_network(seed=0):
    G = nx.gnp_random_graph(5, 0.5, seed=seed, directed=True)
    for u, v in G.edges:
        G[u][v]["weight"] = 1.0
    for v in G:
        G.add_edge(v, v, weight=0.5)
    return StaticGraph.from_networkx(G, nodelist=range(5))


# =========================================================================== first moments
def test_univariate_expected_count_closed_form():
    """E N(T) = mu T/(1-n) - mu n (1 - exp(-beta (1-n) T)) / (beta (1-n)^2), empty history."""
    h = uni()
    n = ALPHA
    for T in (0.5, 5.0, 50.0):
        exact = MU * T / (1 - n) - MU * n * (1 - np.exp(-BETA * (1 - n) * T)) / (BETA * (1 - n) ** 2)
        assert h.analytic("expected_count", t=T)[0] == pytest.approx(exact, rel=1e-10)
    T, R = 50.0, 400
    counts = np.array([h.simulate(h.initial_state(), T=T, rng=g).final_state[0] for g in spawn(0, R)])
    exact = h.analytic("expected_count", t=T)[0]
    assert abs(counts.mean() - exact) < 4 * counts.std(ddof=1) / np.sqrt(R)


def test_multivariate_expected_count_and_stationary_rate():
    g = small_network(1)
    h = Hawkes(g, mu=np.array([0.2, 0.5, 0.1, 0.3, 0.4]), alpha=0.25, kernel=ExponentialKernel(1.5))
    K = 0.25 * g.adjacency().toarray().T
    br = np.max(np.abs(np.linalg.eigvals(K)))
    assert h.analytic("branching_ratio") == pytest.approx(br) and br < 1
    stat = np.linalg.solve(np.eye(5) - K, h.mu)
    np.testing.assert_allclose(h.analytic("stationary_rate"), stat, rtol=1e-10)
    # the transient expected intensity tends to the stationary rate
    np.testing.assert_allclose(h.analytic("expected_intensity", t=200.0), stat, rtol=1e-8)
    T, R = 40.0, 300
    counts = np.array([h.simulate(h.initial_state(), T=T, rng=s).final_state for s in spawn(1, R)])
    exact = h.analytic("expected_count", t=T)
    se = counts.std(axis=0, ddof=1) / np.sqrt(R)
    assert np.all(np.abs(counts.mean(axis=0) - exact) < 4 * se), (counts.mean(axis=0), exact)


def test_excitation_follows_arc_direction():
    # 0 -> 1 only: node 0 is a pure Poisson stream, node 1 is driven by node 0
    g = StaticGraph(np.array([[0, 1.0], [0, 0]]), directed=True)
    h = Hawkes(g, mu=np.array([1.0, 0.0]), alpha=0.7, kernel=ExponentialKernel(3.0))
    T = 20.0
    exact = h.analytic("expected_count", t=T)
    assert exact[0] == pytest.approx(T)
    assert exact[1] == pytest.approx(0.7 * (T - (1 - np.exp(-3 * T)) / 3))
    res = h.simulate(h.initial_state(), T=T, rng=3)
    ev = res.meta["events"]
    first0 = ev.times[ev.streams == 0].min()
    assert np.all(ev.times[ev.streams == 1] > first0)


@pytest.mark.slow
def test_count_variance_matches_bartlett_spectrum():
    """Var N(T) / T -> mu / (1 - n)^3 (Hawkes 1971: spectral density at 0)."""
    h = uni()
    T, R = 400.0, 1000
    counts = np.array([h.simulate(h.initial_state(), T=T, rng=g).final_state[0] for g in spawn(2, R)])
    target = MU / (1 - ALPHA) ** 3
    rel = counts.var(ddof=1) / T / target - 1
    assert abs(rel) < 4 * np.sqrt(2 / (R - 1)) + 0.02  # sampling error of a variance + O(1/T) transient


def test_history_excites_descendants():
    """mu = 0, one past event: the expected number of descendants is n / (1 - n)."""
    h = uni(mu=0.0)
    hist = h.initial_state(history=([0.0], [0]))
    R = 3000
    sizes = np.array([h.simulate(hist, T=200.0, rng=g).final_state[0] for g in spawn(3, R)])
    n = ALPHA
    assert abs(sizes.mean() - n / (1 - n)) < 4 * np.sqrt(n / (1 - n) ** 3 / R)


# =========================================================================== goodness of fit
@pytest.mark.parametrize("kernel", [ExponentialKernel(BETA), PowerLawKernel(c=0.5, p=2.5)], ids=repr)
def test_time_rescaling_gives_unit_exponentials_univariate(kernel):
    h = uni(kernel)
    ev = h.simulate(h.initial_state(), T=1500.0, rng=4).meta["events"]
    iv = h.rescaled_intervals(ev, 1500.0)[0]
    assert iv.size > 1000
    assert stats.kstest(iv, "expon").pvalue > 1e-3
    # a wrong model is rejected by the same test
    wrong = uni(kernel, alpha=0.0, mu=len(iv) / 1500.0)
    assert stats.kstest(wrong.rescaled_intervals(ev, 1500.0)[0], "expon").pvalue < 1e-6


def test_time_rescaling_multivariate():
    g = small_network(2)
    h = Hawkes(g, mu=0.3, alpha=0.25, kernel=ExponentialKernel(1.0))
    ev = h.simulate(h.initial_state(), T=800.0, rng=5).meta["events"]
    for iv in h.rescaled_intervals(ev, 800.0):
        assert iv.size > 100
        assert stats.kstest(iv, "expon").pvalue > 1e-4  # 5 tests


# =========================================================================== fit
def _assert_recovered(res, truth):
    for name, val in truth.items():
        i = res.names.index(name)
        assert np.isfinite(res.se[i]), f"no SE for {name}"
        assert abs(res.theta[i] - val) < 4 * res.se[i], (name, res.theta[i], val, res.se[i])


@pytest.mark.slow
def test_fit_exponential_univariate():
    h = uni()
    ev = h.simulate(h.initial_state(), T=3000.0, rng=6).meta["events"]
    start = uni(mu=1.0, alpha=0.3, kernel=ExponentialKernel(1.0))
    fitted, res = start.fit(ev, 3000.0)
    assert res.success
    _assert_recovered(res, {"mu": MU, "alpha": ALPHA, "beta": BETA})
    assert res.loglik >= h.log_likelihood(ev, 3000.0)
    assert fitted.log_likelihood(ev, 3000.0) == pytest.approx(res.loglik)


@pytest.mark.slow
def test_fit_power_law_univariate():
    truth = PowerLawKernel(c=0.5, p=2.5)
    h = uni(truth, mu=0.8, alpha=0.5)
    ev = h.simulate(h.initial_state(), T=1500.0, rng=7).meta["events"]
    fitted, res = uni(PowerLawKernel(c=1.0, p=2.0), mu=1.0, alpha=0.3).fit(ev, 1500.0)
    assert res.success
    _assert_recovered(res, {"mu": 0.8, "alpha": 0.5, "c": 0.5, "p": 2.5})


@pytest.mark.slow
def test_fit_network():
    g = small_network(3)
    h = Hawkes(g, mu=0.3, alpha=0.25, kernel=ExponentialKernel(1.5))
    ev = h.simulate(h.initial_state(), T=1500.0, rng=8).meta["events"]
    _, res = Hawkes(g, mu=0.5, alpha=0.1, kernel=ExponentialKernel(1.0)).fit(ev, 1500.0)
    _assert_recovered(res, {"mu": 0.3, "alpha": 0.25, "beta": 1.5})


# =========================================================================== validation
def test_hawkes_validation_and_supercritical():
    with pytest.raises(ValueError):
        uni(alpha=-0.1)
    with pytest.raises(ValueError):
        Hawkes(small_network(), mu=np.ones(3), alpha=0.1, kernel=ExponentialKernel(1.0))
    with pytest.raises(TypeError):
        Hawkes.univariate(mu=1, alpha=0.5, kernel="exp")
    with pytest.raises(ValueError, match="after t0"):
        uni().initial_state(history=([1.0], [0]), t0=0.0)
    hot = uni(alpha=1.2)
    with pytest.raises(ValueError, match="not stationary"):
        hot.analytic("stationary_rate")
    res = hot.simulate(hot.initial_state(), T=1e9, rng=0, max_events=300)
    assert res.meta["stop_reason"] == "max_events"
    with pytest.raises(ValueError, match="exponential"):
        uni(PowerLawKernel(1, 2)).analytic("expected_count", t=1.0)
    assert Hawkes.supports(Capability.FIT) and Hawkes.supports(Capability.ANALYTIC)


# =========================================================================== HawkesN
def test_hawkesn_is_population_level_and_bounded():
    m = HawkesN(N=30, kappa=5.0, kernel=ExponentialKernel(1.0))
    assert m.substrate is None and m.n == 1
    with pytest.raises(TypeError, match="no substrate"):
        Model.__init__(m, small_network())  # the base class refuses a substrate for population models
    for g in spawn(9, 50):
        res = m.simulate(m.initial_state(n_initial=1), rng=g)
        assert res.meta["stop_reason"] == "quiescent"
        assert 1 + res.final_state[0] <= 30
    with pytest.raises(ValueError):
        m.initial_state(n_initial=31)


def test_hawkesn_sir_parameters_and_final_size_equation():
    m = HawkesN(N=1000, kappa=2.0, kernel=ExponentialKernel(0.5))
    assert m.analytic("sir_parameters") == {"beta": 1.0, "gamma": 0.5}
    from scipy.optimize import brentq
    s0 = 0.95
    s_inf = brentq(lambda s: s - s0 * np.exp(-2.0 * (1 - s)), 1e-9, 0.5, xtol=1e-15)
    assert m.analytic("final_size", i0=0.05) == pytest.approx(1 - s_inf, abs=1e-12)


def test_hawkesn_time_rescaling():
    m = HawkesN(N=3000, kappa=1.8, kernel=PowerLawKernel(c=0.5, p=2.2))
    ev = m.simulate(m.initial_state(n_initial=20), rng=10).meta["events"]
    iv = m.rescaled_intervals(ev, ev.times[-1])
    assert iv.size > 500
    assert stats.kstest(iv, "expon").pvalue > 1e-3


@pytest.mark.slow
def test_hawkesn_fit_recovers_kappa_and_theta():
    m = HawkesN(N=5000, kappa=2.0, kernel=ExponentialKernel(1.0))
    ev = m.simulate(m.initial_state(n_initial=50), rng=11).meta["events"]
    T = ev.times[-1]
    _, res = HawkesN(N=5000, kappa=1.0, kernel=ExponentialKernel(0.5)).fit(ev, T)
    assert res.names == ("kappa", "beta")
    _assert_recovered(res, {"kappa": 2.0, "beta": 1.0})
