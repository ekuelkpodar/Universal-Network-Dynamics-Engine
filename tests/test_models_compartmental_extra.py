"""PM-001 SI, PM-004 SIRS, PM-005 SEIR and PM-006 SEIRS."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse, stats
from scipy.optimize import brentq
from scipy.sparse import csgraph

from unde.core import spawn
from unde.engines.e1_discrete import sample_counts
from unde.models import SEIR, SEIRS, SI, SIRS, SIS
from unde.substrates import StaticGraph


def complete(N):
    return StaticGraph(sparse.csr_array(np.ones((N, N)) - np.eye(N)), directed=False)


# =========================================================================== SI
def test_si_complete_graph_takeover_time_is_exact():
    """E[T] = sum_{m=1}^{N-1} 1 / (beta m (N - m)) from one seed on K_N."""
    N, beta, R = 30, 0.2, 3000
    m = SI(complete(N), beta=beta)
    x0 = m.initial_state(infected=[0])
    T = np.array([m.simulate(x0, rng=g).times[-1] for g in spawn(11, R)])
    expect = m.analytic("complete_graph_takeover_time")
    assert np.isclose(expect, sum(1 / (beta * k * (N - k)) for k in range(1, N)))
    assert abs(T.mean() - expect) < 4 * T.std(ddof=1) / np.sqrt(R)


def test_si_is_first_passage_percolation():
    """Infection times = shortest-path distances from the seed with
    independent Exp(beta A[j, i]) arc lengths. Compared in distribution
    (two-sample KS) on the takeover time and the time to infect half."""
    rng = np.random.default_rng(5)
    G = nx.gnp_random_graph(25, 0.2, seed=8, directed=True)
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.5, 2.0)
    G = G.subgraph(nx.descendants(G, 0) | {0}).copy()
    g = StaticGraph.from_networkx(G)
    n, beta, R = g.n_nodes, 0.7, 1500
    m = SI(g, beta=beta)
    x0 = m.initial_state(infected=[0])
    half = n // 2
    sim_T, sim_half = [], []
    for gen in spawn(12, R):
        res = m.simulate(x0, rng=gen)
        sim_T.append(res.times[-1])
        sim_half.append(res.times[np.argmax(res["I"] >= half)])
    A = sparse.coo_array(g.adjacency())
    fpp_T, fpp_half = [], []
    for _ in range(R):
        L = sparse.csr_array((rng.exponential(1 / (beta * A.data)), (A.row, A.col)), shape=A.shape)
        d = csgraph.dijkstra(L, indices=0)
        fpp_T.append(d.max())
        fpp_half.append(np.sort(d)[half - 1])
    assert stats.ks_2samp(sim_T, fpp_T).pvalue > 1e-3
    assert stats.ks_2samp(sim_half, fpp_half).pvalue > 1e-3


def test_si_mean_field_is_sis_without_recovery():
    N = 40
    si, sis = SI(complete(N), beta=0.05), SIS(complete(N), beta=0.05, mu=0.0)
    t = np.linspace(0, 5, 11)
    np.testing.assert_allclose(si.analytic("mean_field", t=t, i0=0.1), sis.analytic("mean_field", t=t, i0=0.1),
                               rtol=1e-12)


# =========================================================================== SIRS
def test_sirs_mean_field_reaches_endemic_state_and_limits():
    N = 100
    k = N - 1
    m = SIRS(complete(N), beta=3 / k, gamma=1.0, omega=0.5)
    s_, i_, r_ = m.analytic("endemic_state")
    assert np.isclose(s_, 1 / 3) and np.isclose(i_, 0.5 * (2 / 3) / 1.5) and np.isclose(s_ + i_ + r_, 1)
    traj = m.analytic("mean_field", t=np.linspace(0, 200, 5), i0=0.01)
    np.testing.assert_allclose(traj[-1], [s_, i_, r_], atol=1e-8)
    np.testing.assert_allclose(traj.sum(axis=1), 1, atol=1e-10)
    # omega -> inf: SIS endemic level 1 - gamma / (beta k)
    fast = SIRS(complete(N), beta=3 / k, gamma=1.0, omega=1e6).analytic("endemic_state")
    assert np.isclose(fast[1], 1 - 1 / 3, atol=1e-5)
    # omega = 0: the trajectory ends at the SIR final size, i -> 0
    sir_like = SIRS(complete(N), beta=3 / k, gamma=1.0, omega=0.0)
    end = sir_like.analytic("mean_field", t=[0.0, 200.0], i0=0.01)[-1]
    s0 = 0.99
    s_inf = brentq(lambda s: s - s0 * np.exp(-3 * (1 - s)), 1e-12, 1 / 3)
    assert np.isclose(end[0], s_inf, atol=1e-8) and end[1] < 1e-8
    # Below threshold: disease-free
    np.testing.assert_array_equal(SIRS(complete(N), beta=0.5 / k, gamma=1, omega=1).analytic("endemic_state"),
                                  [1, 0, 0])


@pytest.mark.slow
def test_sirs_endemic_prevalence_matches_mean_field():
    """K_500, beta k = 3, gamma = 1, omega = 0.5: time-averaged prevalence
    over t in [30, 130] matches i* = 2/9 (measured bias at N = 250, 500, 1000:
    -0.0015, -0.0001, +0.0009, each within 2.4 SE)."""
    N, R = 500, 20
    m = SIRS(complete(N), beta=3 / (N - 1), gamma=1.0, omega=0.5)
    grid = np.linspace(30, 130, 1001)
    vals = []
    for g in spawn(7, R):
        res = m.simulate(m.initial_state(fraction=0.1, rng=g), rng=g, t_max=130)
        vals.append((sample_counts(res.times, res["I"], grid) / N).mean())
    vals = np.array(vals)
    i_star = m.analytic("endemic_state")[1]
    assert abs(vals.mean() - i_star) < 4 * vals.std(ddof=1) / np.sqrt(R)
    assert abs(vals.mean() - i_star) < 0.005


def test_sirs_needs_stopping_rule_and_conserves():
    G = nx.erdos_renyi_graph(200, 0.05, seed=1)
    m = SIRS(StaticGraph.from_networkx(G), beta=0.4, gamma=1.0, omega=0.3)
    with pytest.raises(ValueError):
        m.simulate(m.initial_state(count=5, rng=1), rng=2)
    res = m.simulate(m.initial_state(count=5, rng=1), rng=2, t_max=20)
    assert np.all(res["S"] + res["I"] + res["R"] == 200)


# =========================================================================== SEIR
def test_seir_growth_rate_matches_mean_field():
    N = 100
    k = N - 1
    beta_k, sigma, gamma = 2.5, 0.8, 1.0
    m = SEIR(complete(N), beta=beta_k / k, sigma=sigma, gamma=gamma)
    r = m.analytic("growth_rate")
    assert np.isclose((r + sigma) * (r + gamma), sigma * beta_k)
    t = np.linspace(0, 20, 201)
    traj = m.analytic("mean_field", t=t, i0=1e-9)
    slope = np.polyfit(t[100:], np.log(traj[100:, 2]), 1)[0]  # after the initial transient
    assert abs(slope - r) < 1e-3
    np.testing.assert_allclose(traj.sum(axis=1), 1, atol=1e-10)


def test_seir_mean_field_final_size_equals_sir():
    N = 100
    m = SEIR(complete(N), beta=2.0 / (N - 1), sigma=0.3, gamma=1.0)
    end = m.analytic("mean_field", t=[0.0, 400.0], i0=0.02)[-1]
    assert np.isclose(end[3], m.analytic("final_size", i0=0.02), atol=1e-7)
    s0 = 0.98
    s_inf = brentq(lambda s: s - s0 * np.exp(-2 * (1 - s)), 1e-12, 0.5, xtol=1e-15)
    assert np.isclose(m.analytic("final_size", i0=0.02), 1 - s_inf, atol=1e-12)
    assert np.isclose(m.analytic("R0"), 2.0)


@pytest.mark.slow
def test_seir_final_size_matches_final_size_equation():
    """K_2000, R0 = 2: the latent stage leaves the Kermack-McKendrick final size unchanged."""
    N, R, i0 = 2000, 30, 0.05
    m = SEIR(complete(N), beta=2.0 / (N - 1), sigma=0.5, gamma=1.0)
    finals = []
    for g in spawn(21, R):
        res = m.simulate(m.initial_state(fraction=i0, rng=g), rng=g)
        assert res.meta["stop_reason"] == "absorbing"
        finals.append(res["R"][-1] / N)
    finals = np.array(finals)
    assert abs(finals.mean() - m.analytic("final_size", i0=i0)) < 4 * finals.std(ddof=1) / np.sqrt(R)


def test_seir_latent_period_is_exponential():
    """With beta = 0 each seed's E -> I -> R path is sigma then gamma: the
    count still infectious at t is N (sigma e^{-gamma t} - gamma e^{-sigma t}) / (sigma - gamma)
    starting from E. Checked via a seed in E."""
    N, sigma, gamma = 4000, 2.0, 0.5
    g = StaticGraph(sparse.csr_array((N, N)), directed=False)
    m = SEIR(g, beta=0.0, sigma=sigma, gamma=gamma)
    t = np.array([0.5, 1.0, 2.0, 4.0])
    res = m.simulate(np.ones(N, dtype=np.int64), rng=3)
    I = sample_counts(res.times, res["I"], t) / N
    p = sigma * (np.exp(-gamma * t) - np.exp(-sigma * t)) / (sigma - gamma)
    assert np.all(np.abs(I - p) < 4 * np.sqrt(p * (1 - p) / N))
    assert np.all(m.initial_state(infected=[0, 5]) [[0, 5]] == 2)


# =========================================================================== SEIRS
def test_seirs_endemic_state_balances_flows_and_limits():
    N = 100
    k = N - 1
    bk, sg, g, w = 4.0, 0.5, 1.0, 0.25
    m = SEIRS(complete(N), beta=bk / k, sigma=sg, gamma=g, omega=w)
    s, e, i, r = m.analytic("endemic_state")
    assert np.isclose(s + e + i + r, 1)
    assert np.allclose([bk * s * i, sg * e, g * i], w * r)  # all four flows equal
    traj = m.analytic("mean_field", t=np.linspace(0, 400, 5), i0=0.01)
    np.testing.assert_allclose(traj[-1], [s, e, i, r], atol=1e-7)
    # sigma -> inf: SIRS endemic state (E empties)
    fast = SEIRS(complete(N), beta=bk / k, sigma=1e7, gamma=g, omega=w).analytic("endemic_state")
    np.testing.assert_allclose(fast[[0, 2, 3]], SIRS(complete(N), beta=bk / k, gamma=g, omega=w)
                               .analytic("endemic_state"), atol=1e-6)
    np.testing.assert_array_equal(SEIRS(complete(N), beta=0.5 / k, sigma=1, gamma=1, omega=1)
                                  .analytic("endemic_state"), [1, 0, 0, 0])


def test_seirs_without_waning_is_seir():
    N = 50
    kw = dict(beta=2.0 / (N - 1), sigma=0.7, gamma=1.0)
    seirs, seir = SEIRS(complete(N), omega=0.0, **kw), SEIR(complete(N), **kw)
    t = np.linspace(0, 30, 7)
    np.testing.assert_allclose(seirs.analytic("mean_field", t=t, i0=0.05),
                               seir.analytic("mean_field", t=t, i0=0.05), atol=1e-10)
    x0 = seirs.initial_state(infected=[0, 1])
    a, b = seirs.simulate(x0, rng=4), seir.simulate(x0, rng=4)  # same rule -> same path
    np.testing.assert_array_equal(a.final_state, b.final_state)
    np.testing.assert_allclose(a.times, b.times)


@pytest.mark.slow
def test_seirs_endemic_prevalence_matches_mean_field():
    """K_500, beta k = 4, sigma = 0.5, gamma = 1, omega = 0.25: time-averaged
    infectious fraction over t in [60, 200] matches i*."""
    N, R = 500, 12
    m = SEIRS(complete(N), beta=4 / (N - 1), sigma=0.5, gamma=1.0, omega=0.25)
    grid = np.linspace(60, 200, 701)
    vals = []
    for g in spawn(17, R):
        res = m.simulate(m.initial_state(fraction=0.1, rng=g), rng=g, t_max=200)
        vals.append((sample_counts(res.times, res["I"], grid) / N).mean())
    vals = np.array(vals)
    i_star = m.analytic("endemic_state")[2]
    assert abs(vals.mean() - i_star) < 4 * vals.std(ddof=1) / np.sqrt(R) + 0.002
    assert abs(vals.mean() - i_star) < 0.006
