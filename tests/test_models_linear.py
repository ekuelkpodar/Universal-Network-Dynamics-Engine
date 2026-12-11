"""PM-029 Random Walk with Restart, PM-031 Laplacian diffusion, PM-046 DeGroot,
PM-169 communicability and PM-110 signed consensus."""

import networkx as nx
import numpy as np
import pytest
from scipy import linalg, sparse

from unde.core import Capability
from unde.models import Communicability, DeGroot, LaplacianDiffusion, RandomWalkWithRestart, SignedConsensus
from unde.substrates import StaticGraph


def small_weighted_digraph(seed=0, n=8, p=0.35):
    """Strongly connected, aperiodic weighted digraph."""
    rng = np.random.default_rng(seed)
    while True:
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G) and nx.is_aperiodic(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.5, 2.0)
    return StaticGraph.from_networkx(G)


# =========================================================================== RWR
def test_rwr_matches_closed_form():
    """pi = r (I - (1-r) P^T)^{-1} e, i.e. (I - (1-r) P)^{-1} with column-stochastic P."""
    g = small_weighted_digraph(1)
    r, seeds = 0.15, [2, 5]
    m = RandomWalkWithRestart(g, restart=r, seeds=seeds)
    A = g.adjacency().toarray()
    P_col = (A / A.sum(axis=1, keepdims=True)).T  # column-stochastic
    e = np.zeros(g.n_nodes)
    e[seeds] = 0.5
    expected = r * np.linalg.inv(np.eye(g.n_nodes) - (1 - r) * P_col) @ e
    np.testing.assert_allclose(m.analytic("stationary"), expected, rtol=1e-12)
    res = m.simulate(m.initial_state())
    assert res.meta["converged"]
    np.testing.assert_allclose(res.final_state, expected, rtol=1e-10)
    # from any start the iteration reaches the same scores
    np.testing.assert_allclose(m.simulate(m.initial_state(node=0)).final_state, expected, rtol=1e-10)


def test_rwr_mass_conserved_and_dangling_handled():
    # node 3 is dangling (no out-edges): its mass must return to the restart set
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])
    g = StaticGraph.from_networkx(G)
    m = RandomWalkWithRestart(g, restart=0.2, seeds=[0])
    assert m.params["n_dangling"] == 1
    res = m.simulate(m.initial_state(node=3), n_iter=50, record=True)
    np.testing.assert_allclose(res.states.sum(axis=1), 1.0, atol=1e-14)
    # independent formulation: y = (I - (1-r) P^T)^{-1} e with substochastic P, renormalised
    A = g.adjacency().toarray()
    out = A.sum(axis=1)
    P = np.divide(A, out[:, None], out=np.zeros_like(A), where=out[:, None] > 0)
    e = np.array([1.0, 0, 0, 0])
    y = np.linalg.solve(np.eye(4) - 0.8 * P.T, e)
    np.testing.assert_allclose(m.analytic("stationary"), y / y.sum(), rtol=1e-12)


def test_rwr_restart_one_is_restart_distribution():
    g = small_weighted_digraph(2)
    m = RandomWalkWithRestart(g, restart=1.0, seeds=[4])
    np.testing.assert_allclose(m.analytic("stationary"), np.eye(g.n_nodes)[4])


def test_rwr_validation():
    g = small_weighted_digraph(3)
    with pytest.raises(ValueError):
        RandomWalkWithRestart(g, restart=0.0, seeds=[0])
    with pytest.raises(ValueError):
        RandomWalkWithRestart(g, restart=0.1)
    with pytest.raises(ValueError):
        RandomWalkWithRestart(g, restart=0.1, restart_distribution=np.ones(g.n_nodes))
    m = RandomWalkWithRestart(g, restart=0.1, seeds=[0])
    with pytest.raises(ValueError, match="probability vector"):
        m.simulate(np.ones(g.n_nodes))


# =========================================================================== Laplacian
def test_laplacian_conserves_mass_undirected_and_directed():
    times = np.linspace(0, 5, 11)
    und = StaticGraph.from_networkx(nx.karate_club_graph())  # weighted undirected
    dig = small_weighted_digraph(4)
    for g in (und, dig):
        m = LaplacianDiffusion(g, D=0.7)
        x0 = np.random.default_rng(0).random(g.n_nodes)
        res = m.simulate(x0, times=times)
        np.testing.assert_allclose(res["total"], x0.sum(), rtol=1e-12)


def test_laplacian_converges_to_uniform_on_connected_graph():
    g = StaticGraph.from_networkx(nx.connected_watts_strogatz_graph(40, 4, 0.2, seed=1))
    m = LaplacianDiffusion(g)
    x0 = m.initial_state(node=0, mass=40.0)
    lam2 = np.sort(np.linalg.eigvalsh(m.L.toarray()))[1]  # algebraic connectivity
    t = 30.0 / lam2
    res = m.simulate(x0, times=[t])
    np.testing.assert_allclose(res.final_state, np.ones(40), atol=1e-9)
    np.testing.assert_allclose(m.analytic("stationary", x0=x0), np.ones(40), rtol=1e-12)


def test_laplacian_matches_spectral_solution():
    g = StaticGraph.from_networkx(nx.karate_club_graph())
    D = 0.3
    m = LaplacianDiffusion(g, D=D)
    L = m.L.toarray()
    lam, V = np.linalg.eigh(L)
    x0 = np.random.default_rng(1).normal(size=g.n_nodes)
    times = np.array([0.0, 0.1, 1.0, 4.0])
    res = m.simulate(x0, times=times)
    for t, x in zip(times, res.states):
        np.testing.assert_allclose(x, V @ (np.exp(-D * lam * t) * (V.T @ x0)), rtol=1e-9, atol=1e-12)


def test_laplacian_directed_limits():
    g = small_weighted_digraph(5)
    x0 = np.random.default_rng(2).random(g.n_nodes)
    diff = LaplacianDiffusion(g, convention="diffusion")
    cons = LaplacianDiffusion(g, convention="consensus")
    T = [200.0]
    np.testing.assert_allclose(diff.simulate(x0, times=T).final_state, diff.analytic("stationary", x0=x0), atol=1e-10)
    np.testing.assert_allclose(cons.simulate(x0, times=T).final_state, cons.analytic("stationary", x0=x0), atol=1e-10)
    # consensus convention fixes constants; diffusion convention conserves the sum
    np.testing.assert_allclose(cons.simulate(np.ones(g.n_nodes), times=[3.0]).final_state, 1.0, atol=1e-12)
    # independent check of pi: kernel of the CTMC generator Q = A - diag(out)
    A = g.adjacency().toarray()
    Q = A - np.diag(A.sum(axis=1))
    w, V = np.linalg.eig(Q.T)
    pi = np.real(V[:, np.argmin(np.abs(w))])
    pi /= pi.sum()
    np.testing.assert_allclose(diff.analytic("stationary", x0=x0), x0.sum() * pi, rtol=1e-9)


def test_laplacian_stationary_requires_connectivity():
    g = StaticGraph.from_networkx(nx.disjoint_union(nx.path_graph(3), nx.path_graph(3)))
    with pytest.raises(np.linalg.LinAlgError):
        LaplacianDiffusion(g).analytic("stationary", x0=np.ones(6))


# =========================================================================== DeGroot
def test_degroot_converges_to_left_eigenvector_consensus():
    rng = np.random.default_rng(6)
    n = 12
    W = rng.random((n, n)) * (rng.random((n, n)) < 0.4) + np.eye(n) * 0.1  # self-trust -> aperiodic
    W /= W.sum(axis=1, keepdims=True)
    m = DeGroot.from_trust_matrix(W)
    np.testing.assert_allclose(m.trust_matrix().toarray(), W, rtol=1e-12)
    x0 = rng.normal(size=n)
    # independent left eigenvector: pi W = pi
    w, V = np.linalg.eig(W.T)
    pi = np.real(V[:, np.argmin(np.abs(w - 1))])
    pi /= pi.sum()
    res = m.simulate(m.initial_state(values=x0))
    assert res.meta["converged"]
    np.testing.assert_allclose(res.final_state, pi @ x0, rtol=1e-10)
    np.testing.assert_allclose(m.analytic("influence"), pi, atol=1e-12)
    assert m.analytic("consensus", x0=x0) == pytest.approx(pi @ x0, rel=1e-12)


def test_degroot_from_graph_rows_normalised_and_dangling_rejected():
    g = small_weighted_digraph(7)
    W = DeGroot(g).trust_matrix()
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="trust someone"):
        DeGroot(StaticGraph.from_networkx(nx.DiGraph([(0, 1)])))


def test_degroot_periodic_trust_does_not_converge():
    m = DeGroot.from_trust_matrix(np.array([[0, 1.0], [1.0, 0]]))
    res = m.simulate(np.array([0.0, 1.0]), max_iter=100)
    assert not res.meta["converged"]
    np.testing.assert_array_equal(res.final_state, [0.0, 1.0])  # even number of swaps


def test_linear_models_declare_analytic():
    for cls in (RandomWalkWithRestart, LaplacianDiffusion, DeGroot):
        assert cls.supports(Capability.ANALYTIC) and not cls.supports(Capability.FIT)


# =========================================================================== communicability
def test_communicability_is_the_damped_walk_count():
    g = small_weighted_digraph(seed=3)
    beta = 0.7
    m = Communicability(g, beta=beta)
    A = g.adjacency().toarray()
    series, term = np.eye(g.n_nodes), np.eye(g.n_nodes)
    for k in range(1, 40):
        term = term @ A * beta / k
        series += term
    G = m.analytic("matrix")
    np.testing.assert_allclose(G, series, rtol=1e-12)
    out = m.simulate(m.initial_state(nodes=[0, 4])).final_state
    np.testing.assert_allclose(out.T, G[[0, 4]], rtol=1e-10)  # rows: walks out of each source


def test_communicability_complete_graph_closed_form_and_symmetric_path():
    n, beta = 7, 0.9
    K = StaticGraph.from_networkx(nx.complete_graph(n))
    m = Communicability(K, beta=beta)
    G = m.analytic("matrix")
    gpp, gpq = m.analytic("complete_graph")
    np.testing.assert_allclose(np.diag(G), gpp, rtol=1e-12)
    np.testing.assert_allclose(G[~np.eye(n, dtype=bool)], gpq, rtol=1e-12)
    np.testing.assert_allclose(m.analytic("subgraph_centrality"), gpp, rtol=1e-12)
    np.testing.assert_allclose(G, linalg.expm(beta * nx.to_numpy_array(nx.complete_graph(n))), rtol=1e-12)


# =========================================================================== signed consensus
def signed_ring(balanced: bool):
    """6-cycle plus a chord; balanced = two camps {0,1,2} and {3,4,5}."""
    camp = np.array([1, 1, 1, -1, -1, -1])
    edges = [(i, (i + 1) % 6) for i in range(6)] + [(0, 3)]
    A = np.zeros((6, 6))
    rng = np.random.default_rng(4)
    for i, j in edges:
        w = rng.uniform(0.5, 2.0) * camp[i] * camp[j]
        A[i, j] = A[j, i] = w
    if not balanced:
        A[0, 1] = A[1, 0] = -abs(A[0, 1])  # a negative link inside a camp: frustrated cycle
    return StaticGraph(sparse.csr_array(A), directed=False), camp


def test_signed_consensus_bipartite_limit_when_balanced():
    g, camp = signed_ring(True)
    m = SignedConsensus(g)
    sigma = m.analytic("gauge")
    assert np.array_equal(sigma, camp) or np.array_equal(sigma, -camp)
    x0 = np.array([0.3, -1.0, 2.0, 0.5, 1.5, -0.2])
    limit = m.analytic("stationary", x0=x0)
    np.testing.assert_allclose(limit, (camp @ x0 / 6) * camp)
    res = m.simulate(x0, times=[0.0, 200.0])
    np.testing.assert_allclose(res.final_state, limit, atol=1e-9)
    np.testing.assert_allclose(camp @ res.states[-1], camp @ x0, atol=1e-9)  # sigma . x is conserved


def test_signed_consensus_decays_to_zero_when_unbalanced():
    g, _ = signed_ring(False)
    m = SignedConsensus(g)
    assert m.analytic("gauge") is None
    x0 = np.array([0.3, -1.0, 2.0, 0.5, 1.5, -0.2])
    np.testing.assert_allclose(m.simulate(x0, times=200.0).final_state, 0, atol=1e-9)
    np.testing.assert_array_equal(m.analytic("stationary", x0=x0), 0)
