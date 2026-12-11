"""PM-051 Ising model with Glauber dynamics."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from unde.core import spawn
from unde.models import IsingGlauber
from unde.substrates import StaticGraph


def small_weighted_graph():
    """5 nodes, symmetric couplings of both signs, a frustrated triangle."""
    edges = [(0, 1, 1.0), (1, 2, 0.6), (2, 0, -0.8), (2, 3, 1.3), (3, 4, 0.4), (4, 0, 0.9)]
    A = np.zeros((5, 5))
    for i, j, w in edges:
        A[i, j] = A[j, i] = w
    return StaticGraph(sparse.csr_array(A), directed=False)


def config_index(states):
    return (np.asarray(states) << np.arange(states.shape[-1])).sum(axis=-1)


def assert_matches_law(model, idx, n_batches=20):
    """Sampled configurations ``idx`` follow the Boltzmann law: each
    configuration's frequency within 5 batch-means standard errors, and the
    mean energy and magnetisation within 4 (these catch a 10% error in T)."""
    p = model.analytic("boltzmann")
    batches = np.array_split(idx, n_batches)
    freq = np.array([np.bincount(b, minlength=len(p)) / len(b) for b in batches])
    est, se = freq.mean(axis=0), freq.std(axis=0, ddof=1) / np.sqrt(n_batches)
    assert np.all(np.abs(est - p) < 5 * se + 2e-3), (est, p, se)
    X = (np.arange(len(p))[:, None] >> np.arange(model.n)) & 1
    energy = np.array([model.analytic("energy", x=x) for x in X])
    for obs in (energy, (2 * X - 1).sum(axis=1)):
        b = np.array([obs[x].mean() for x in batches])
        assert abs(b.mean() - p @ obs) < 4 * b.std(ddof=1) / np.sqrt(n_batches)


def test_energy_matches_brute_force():
    g = small_weighted_graph()
    m = IsingGlauber(g, T=1.0, J=0.7, h=-0.3)
    A = g.adjacency().toarray()
    x = np.array([1, 0, 0, 1, 1])
    s = 2 * x - 1
    E = -0.7 * sum(A[i, j] * s[i] * s[j] for i in range(5) for j in range(i + 1, 5)) + 0.3 * s.sum()
    assert np.isclose(m.analytic("energy", x=x), E)
    p = m.analytic("boltzmann")
    i = config_index(x)
    assert np.isclose(p[i] / p[0], np.exp(-(E - m.analytic("energy", x=np.zeros(5))) / 1.0))


@pytest.mark.slow
def test_glauber_continuous_time_stationary_law_is_boltzmann():
    g = small_weighted_graph()
    m = IsingGlauber(g, T=1.2, J=1.0, h=0.25)
    grid = np.arange(20.0, 20_020.0, 0.5)
    res = m.simulate(m.initial_state(up=[]), rng=3, t_max=grid[-1] + 1, t_eval=grid)
    assert_matches_law(m, config_index(res.states))


@pytest.mark.slow
def test_heat_bath_sweeps_stationary_law_is_boltzmann():
    g = small_weighted_graph()
    m = IsingGlauber(g, T=0.9, J=1.0, h=-0.4)
    res = m.simulate(m.initial_state(up=[0, 1, 2, 3, 4]), rng=4, method="sequential",
                     n_steps=40_000, record_states=True)
    assert_matches_law(m, config_index(res.states[20:]))


def test_glauber_rates():
    """w = 1 / (1 + exp(2 s H / T)) with H = J sum_j A_ji s_j + h; T = 0 is the step function."""
    g = StaticGraph.from_edges(3, [(0, 2), (1, 2)], directed=True)
    rule = IsingGlauber(g, T=2.0, J=0.5, h=0.1).rule()
    x = np.array([1, 1, 0])
    from unde.engines.e1_discrete import neighbour_counts
    C = neighbour_counts(g, x, 2)
    H = 0.5 * 2 + 0.1
    assert np.isclose(rule.hazards(np.array([2]), x, C, None)[0, 0], 1 / (1 + np.exp(2 * -1 * H / 2.0)))
    zero = IsingGlauber(g, T=0.0, J=1.0).rule()
    for x, expect in (([1, 1, 0], 1.0), ([1, 0, 0], 0.5), ([0, 0, 0], 0.0)):
        x = np.array(x)
        assert zero.hazards(np.array([2]), x, neighbour_counts(g, x, 2), None).sum() == expect


@pytest.mark.slow
def test_ring_magnetization_decay_is_glauber_exact():
    """Unweighted ring, h = 0, all spins up: E[m(t)] = exp(-(1 - tanh(2J/T)) t)."""
    N, R = 60, 300
    g = StaticGraph.from_networkx(nx.cycle_graph(N))
    m = IsingGlauber(g, T=1.5, J=1.0)
    t = np.array([0.5, 1.0, 2.0, 4.0])
    x0 = m.initial_state(up=np.arange(N))
    mags = np.array([(2 * m.simulate(x0, rng=gen, t_max=4.5, t_eval=t).states - 1).mean(axis=1)
                     for gen in spawn(8, R)])
    expect = m.analytic("ring_magnetization", t=t, m0=1.0)
    se = mags.std(axis=0, ddof=1) / np.sqrt(R)
    assert np.all(np.abs(mags.mean(axis=0) - expect) < 4 * se)


def test_closed_forms_check_their_assumptions():
    directed = StaticGraph.from_edges(3, [(0, 1), (1, 2)], directed=True)
    with pytest.raises(ValueError):
        IsingGlauber(directed, T=1.0).analytic("boltzmann")
    ring = StaticGraph.from_networkx(nx.cycle_graph(5))
    with pytest.raises(ValueError):
        IsingGlauber(ring, T=1.0, h=0.2).analytic("ring_magnetization", t=1.0, m0=1.0)
    with pytest.raises(ValueError):
        IsingGlauber(ring, T=-1.0)
    with pytest.raises(ValueError):  # never absorbs
        IsingGlauber(ring, T=1.0).simulate(np.zeros(5, dtype=int), rng=1)
