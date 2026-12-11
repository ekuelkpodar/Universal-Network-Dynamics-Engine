"""PM-147 insulated heat diffusion, PM-034 advection-diffusion,
PM-033 fractional diffusion and PM-148 continuous-time quantum walk."""

import networkx as nx
import numpy as np
import pytest
from scipy import linalg, stats

from unde.models import (
    AdvectionDiffusion, FractionalDiffusion, InsulatedHeatDiffusion, LaplacianDiffusion, QuantumWalk,
    RandomWalkWithRestart,
)
from unde.substrates import StaticGraph


def weighted_digraph(seed=81, n=8):
    rng = np.random.default_rng(seed)
    while True:
        G = nx.gnp_random_graph(n, 0.35, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.3, 2.0)
    return StaticGraph.from_networkx(G)


# =========================================================================== PM-147
def test_insulated_heat_equilibrium_and_exact_transient():
    g = weighted_digraph()
    m = InsulatedHeatDiffusion(g, gamma=0.6)
    M = m.M.toarray()
    b = np.zeros(g.n_nodes)
    b[[1, 4]] = [2.0, 0.5]
    x_star = m.analytic("equilibrium", sources=b)
    np.testing.assert_allclose(M @ x_star, b, atol=1e-12)
    x0 = np.linspace(0, 1, g.n_nodes)
    t = np.array([0.3, 2.0, 7.0])
    res = m.simulate(x0, times=t, sources=b)
    expect = np.array([x_star + linalg.expm(-M * tk) @ (x0 - x_star) for tk in t])
    np.testing.assert_allclose(res.states, expect, rtol=1e-9, atol=1e-12)


def test_insulated_influence_is_absorption_law_of_killed_walk():
    """F[:, s] = where a walker from s (arc rates A) is killed at rate gamma; columns sum to 1."""
    g = weighted_digraph(seed=82, n=6)
    gamma = 0.8
    F = InsulatedHeatDiffusion(g, gamma=gamma).analytic("influence")
    np.testing.assert_allclose(F.sum(axis=0), 1.0, atol=1e-12)
    A = g.adjacency().toarray()
    out = A.sum(axis=1)
    rng = np.random.default_rng(3)
    R, s = 20_000, 2
    ends = np.zeros(g.n_nodes)
    for _ in range(R):
        i = s
        while rng.random() >= gamma / (gamma + out[i]):
            i = rng.choice(g.n_nodes, p=A[i] / out[i])
        ends[i] += 1
    p = F[:, s]
    assert np.all(np.abs(ends / R - p) < 4.5 * np.sqrt(p * (1 - p) / R))


def test_insulated_influence_on_regular_graph_is_rwr():
    """k-regular: gamma (L + gamma I)^-1 e_s = RWR scores with restart gamma / (k + gamma)."""
    k, gamma = 4, 0.7
    g = StaticGraph.from_networkx(nx.random_regular_graph(k, 14, seed=2))
    F = InsulatedHeatDiffusion(g, gamma=gamma).analytic("influence")
    rwr = RandomWalkWithRestart(g, restart=gamma / (k + gamma), seeds=[5]).analytic("stationary")
    np.testing.assert_allclose(F[:, 5], rwr, atol=1e-12)


# =========================================================================== PM-034
def test_pure_advection_is_diffusion_convention_laplacian():
    g = weighted_digraph(seed=83)
    adv, lap = AdvectionDiffusion(g, D=0.0), LaplacianDiffusion(g)
    np.testing.assert_allclose(adv.generator().toarray(), lap.generator().toarray(), atol=1e-15)


def test_advection_on_directed_cycle_is_poisson_rotation():
    """Uniform flow f around a directed N-cycle: mass at k after time t is
    sum_{m = k mod N} Pois(m; f t), exactly."""
    N, f, t = 7, 1.3, 2.4
    g = StaticGraph.from_edges(N, [(i, (i + 1) % N) for i in range(N)], weights=[f] * N, directed=True)
    x = AdvectionDiffusion(g).simulate(np.eye(N)[0], times=[t]).final_state
    pm = stats.poisson.pmf(np.arange(200), f * t)
    expect = np.array([pm[k::N].sum() for k in range(N)])
    np.testing.assert_allclose(x, expect, rtol=1e-10, atol=1e-14)


def test_advection_diffusion_conserves_mass_and_reaches_stationary():
    g = weighted_digraph(seed=84)
    m = AdvectionDiffusion(g, D=0.4)
    x0 = np.random.default_rng(1).uniform(0, 1, g.n_nodes)
    res = m.simulate(x0, times=[0.5, 3.0, 400.0])
    np.testing.assert_allclose(res["total"], x0.sum(), rtol=1e-12)
    np.testing.assert_allclose(res.final_state, m.analytic("stationary", x0=x0), atol=1e-9)
    # divergence-free circulation: uniform stationary state for every D
    N = 6
    circ = StaticGraph.from_edges(N, [(i, (i + 1) % N) for i in range(N)], weights=[2.0] * N, directed=True)
    for D in (0.0, 0.5, 3.0):
        np.testing.assert_allclose(AdvectionDiffusion(circ, D=D).analytic("stationary", x0=np.eye(N)[0]),
                                   1 / N, atol=1e-12)


# =========================================================================== PM-033
def test_fractional_with_g_one_is_laplacian_diffusion():
    g = StaticGraph.from_networkx(nx.connected_watts_strogatz_graph(15, 4, 0.3, seed=1))
    x0 = np.eye(15)[0]
    t = [0.2, 1.0, 5.0]
    np.testing.assert_allclose(FractionalDiffusion(g, g=1.0).simulate(x0, times=t).states,
                               LaplacianDiffusion(g).simulate(x0, times=t).states, atol=1e-12)


def test_fractional_laplacian_is_long_range_and_walk_is_stochastic():
    N, gexp = 9, 0.5
    path = StaticGraph.from_networkx(nx.path_graph(N))
    m = FractionalDiffusion(path, g=gexp)
    Lg = m.analytic("fractional_laplacian")
    off = ~np.eye(N, dtype=bool)
    assert np.all(Lg[off] < 0)  # every pair is coupled, not only neighbours
    np.testing.assert_allclose(Lg.sum(axis=1), 0, atol=1e-12)
    W = m.analytic("walk_matrix")
    assert np.all(W >= -1e-14) and np.allclose(W.sum(axis=1), 1)
    ring = FractionalDiffusion(StaticGraph.from_networkx(nx.cycle_graph(N)), g=gexp)
    mu = 2 - 2 * np.cos(2 * np.pi * np.arange(N) / N)
    np.testing.assert_allclose(ring.analytic("fractional_degree"), np.mean(mu ** gexp), rtol=1e-12)
    res = m.simulate(np.eye(N)[0], times=[0.0, 1.0, 300.0])
    np.testing.assert_allclose(res["total"], 1.0, atol=1e-12)
    np.testing.assert_allclose(res.final_state, m.analytic("stationary", x0=np.eye(N)[0]), atol=1e-9)


# =========================================================================== PM-148
def test_quantum_walk_unitary_and_matches_spectral_form():
    g = StaticGraph.from_networkx(nx.connected_watts_strogatz_graph(10, 4, 0.4, seed=3))
    m = QuantumWalk(g)
    t = np.array([0.5, 2.0, 9.0])
    res = m.simulate(m.initial_state(node=2), times=t)
    np.testing.assert_allclose(res["norm"], 1.0, atol=1e-12)
    for k, tk in enumerate(t):
        np.testing.assert_allclose(res["probability"][k], m.analytic("transition_probability", t=tk)[:, 2],
                                   atol=1e-10)


def test_quantum_walk_complete_graph_return_probability():
    N = 6
    m = QuantumWalk(StaticGraph.from_networkx(nx.complete_graph(N)))
    t = np.linspace(0, 3, 13)
    res = m.simulate(m.initial_state(node=0), times=t)
    np.testing.assert_allclose(res["probability"][:, 0], m.analytic("complete_graph_return", t=t), atol=1e-12)


def test_quantum_walk_long_time_average():
    g = StaticGraph.from_networkx(nx.path_graph(5))
    m = QuantumWalk(g)
    chi = m.analytic("long_time_average")
    np.testing.assert_allclose(chi.sum(axis=0), 1.0, atol=1e-12)
    ts = np.random.default_rng(4).uniform(0, 5000, 4000)
    avg = np.mean([m.analytic("transition_probability", t=tk) for tk in ts], axis=0)
    np.testing.assert_allclose(avg, chi, atol=0.02)
    with pytest.raises(ValueError):
        QuantumWalk(StaticGraph.from_edges(2, [(0, 1)], directed=True))
