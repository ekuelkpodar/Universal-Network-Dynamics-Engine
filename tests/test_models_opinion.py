"""PM-045 voter and PM-047 Friedkin-Johnsen."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from unde.core import spawn
from unde.models import FriedkinJohnsen, Voter
from unde.substrates import StaticGraph


def complete(N):
    return StaticGraph(sparse.csr_array(np.ones((N, N)) - np.eye(N)), directed=False)


def star_with_tail():
    """Hub 0 with 6 leaves, plus a 4-node path hanging off leaf 1: degrees differ a lot."""
    G = nx.star_graph(6)
    nx.add_path(G, [1, 7, 8, 9, 10])
    return StaticGraph.from_networkx(G)


def consensus_rate(model, x0, R, seed):
    wins = []
    for g in spawn(seed, R):
        res = model.simulate(x0, rng=g)
        assert res.meta["stop_reason"] == "absorbing"
        final = res.final_state
        assert final.min() == final.max()
        wins.append(final[0])
    return np.mean(wins)


# =========================================================================== voter
@pytest.mark.parametrize("update", ["node", "link"])
def test_voter_consensus_probability_undirected(update):
    """Hub alone holds opinion 1. Node update: P = d_hub / sum(d) (degree-weighted
    martingale); link update: P = 1/N (plain magnetisation is the martingale)."""
    g = star_with_tail()
    m = Voter(g, update=update)
    x0 = m.initial_state(ones=[0])
    deg = g.out_degree()
    expect = deg[0] / deg.sum() if update == "node" else 1 / g.n_nodes
    assert np.isclose(m.analytic("consensus_probability", x0=x0), expect)
    R = 4000
    p_hat = consensus_rate(m, x0, R, 1 if update == "node" else 2)
    assert abs(p_hat - expect) < 4 * np.sqrt(expect * (1 - expect) / R)


@pytest.mark.parametrize("update", ["node", "link"])
def test_voter_consensus_probability_weighted_digraph(update):
    rng = np.random.default_rng(3)
    while True:
        G = nx.gnp_random_graph(8, 0.4, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.2, 3.0)
    g = StaticGraph.from_networkx(G)
    m = Voter(g, update=update)
    x0 = m.initial_state(ones=[0, 1, 2])
    p = m.analytic("consensus_probability", x0=x0)
    # The weights make sum pi_i x_i a martingale: pi . (expected drift) = 0 for every state.
    A = g.adjacency().toarray()
    B = A.T
    w = m.martingale_weights()
    for x in np.random.default_rng(0).integers(0, 2, (20, 8)):
        rate = B * (x[None, :] != x[:, None])            # i copies j at rate B[i, j] (link)
        if update == "node":
            rate = rate / B.sum(axis=1, keepdims=True)
        drift = (rate * (x[None, :] - x[:, None])).sum(axis=1)
        assert abs(w @ drift) < 1e-12
    R = 3000
    p_hat = consensus_rate(m, x0, R, 5)
    assert abs(p_hat - p) < 4 * np.sqrt(p * (1 - p) / R)


def test_voter_complete_graph_consensus_time_exact():
    N, k, R = 20, 7, 2000
    m = Voter(complete(N))
    T_formula = m.analytic("complete_graph_consensus_time", k=k)
    # Independent reference: first-step equations of the birth-death chain on k ones.
    lam = np.array([2 * j * (N - j) / (N - 1) for j in range(1, N)])
    M = np.zeros((N - 1, N - 1))
    for j in range(N - 1):
        M[j, j] = 1
        if j > 0:
            M[j, j - 1] = -0.5
        if j < N - 2:
            M[j, j + 1] = -0.5
    T = np.linalg.solve(M, 1 / lam)
    assert np.isclose(T_formula, T[k - 1], rtol=1e-12)
    x0 = m.initial_state(ones=np.arange(k))
    times = np.array([m.simulate(x0, rng=g).times[-1] for g in spawn(9, R)])
    assert abs(times.mean() - T_formula) < 4 * times.std(ddof=1) / np.sqrt(R)
    assert m.analytic("complete_graph_consensus_time", k=0) == 0.0


def test_voter_frozen_node_decides():
    """Node 0 listens to nobody and is heard (indirectly) by all: consensus on its opinion."""
    g = StaticGraph.from_edges(5, [(0, 1), (1, 2), (2, 1), (2, 3), (3, 4), (4, 3), (1, 3)], directed=True)
    for update in ("node", "link"):
        m = Voter(g, update=update)
        for x0 in ([1, 0, 0, 0, 0], [0, 1, 1, 1, 1]):
            x0 = np.array(x0)
            assert m.analytic("consensus_probability", x0=x0) == x0[0]
            for gen in spawn(4, 20):
                assert np.all(m.simulate(x0, rng=gen).final_state == x0[0])


def test_voter_two_frozen_nodes_have_no_certain_consensus():
    g = StaticGraph.from_edges(3, [(0, 1), (2, 1)], directed=True)
    with pytest.raises(np.linalg.LinAlgError):
        Voter(g).analytic("consensus_probability", x0=np.array([1, 0, 0]))


def test_voter_validation():
    with pytest.raises(ValueError):
        Voter(complete(3), update="edge")
    with pytest.raises(ValueError):
        Voter(complete(3)).analytic("consensus_probability", x0=np.array([0.5, 0, 1]))
    with pytest.raises(ValueError):
        Voter(complete(3), update="link").analytic("complete_graph_consensus_time", k=1)


# =========================================================================== FJ
def fj_graph(seed=0, n=10):
    rng = np.random.default_rng(seed)
    while True:
        G = nx.gnp_random_graph(n, 0.35, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G) and nx.is_aperiodic(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.5, 2.0)
    return StaticGraph.from_networkx(G)


def test_fj_iteration_converges_to_closed_form():
    g = fj_graph(1)
    lam = np.random.default_rng(2).uniform(0.3, 0.95, g.n_nodes)
    m = FriedkinJohnsen(g, susceptibility=lam)
    x0 = np.random.default_rng(3).normal(size=g.n_nodes)
    res = m.simulate(x0)
    assert res.meta["converged"]
    W = m.W.toarray()
    L = np.diag(lam)
    closed = np.linalg.solve(np.eye(g.n_nodes) - L @ W, (np.eye(g.n_nodes) - L) @ x0)
    np.testing.assert_allclose(res.final_state, closed, atol=1e-11)
    np.testing.assert_allclose(m.analytic("equilibrium", x0=x0), closed, atol=1e-12)


def test_fj_one_step_and_separate_prejudice():
    g = fj_graph(4)
    lam = 0.6
    m = FriedkinJohnsen(g, susceptibility=lam)
    rng = np.random.default_rng(1)
    x0, u = rng.normal(size=g.n_nodes), rng.normal(size=g.n_nodes)
    one = m.simulate(x0, prejudice=u, n_iter=1).final_state
    np.testing.assert_allclose(one, lam * (m.W @ x0) + (1 - lam) * u, atol=1e-14)
    # Fully stubborn agents never move off their prejudice.
    stubborn = FriedkinJohnsen(g, susceptibility=0.0)
    np.testing.assert_allclose(stubborn.simulate(x0, prejudice=u, n_iter=1).final_state, u)
    np.testing.assert_allclose(m.simulate(x0, prejudice=u).final_state,
                               m.analytic("equilibrium", prejudice=u), atol=1e-11)


def test_fj_validation():
    g = fj_graph(5)
    with pytest.raises(ValueError):
        FriedkinJohnsen(g, susceptibility=1.2)
    with pytest.raises(ValueError):
        FriedkinJohnsen(StaticGraph.from_edges(3, [(0, 1), (1, 0)], directed=True), susceptibility=0.5)
