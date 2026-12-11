"""PM-045 voter, PM-109 noisy voter, PM-105 q-voter, PM-174 zealot voter,
PM-108 majority vote and PM-047 Friedkin-Johnsen."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from unde.core import spawn
from unde.engines.e1_discrete import sample_counts, time_average_counts
from unde.models import FriedkinJohnsen, MajorityVote, NoisyVoter, QVoter, Voter, ZealotVoter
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


# =========================================================================== noisy voter / q-voter
def stationary_histogram(model, N, t_burn, t_end, seed, n_batches=10):
    """Time-averaged law of the number of ones, with batch means across ``n_batches`` runs."""
    hs = []
    for g in spawn(seed, n_batches):
        res = model.simulate(model.initial_state(count=N // 2, rng=g), rng=g, method="gillespie", t_max=t_end)
        hs.append(time_average_counts(res.times, res["opinion1"], t_burn, t_end, N + 1))
    hs = np.array(hs)
    return hs.mean(axis=0), hs.std(axis=0, ddof=1) / np.sqrt(n_batches)


@pytest.mark.parametrize("update", ["node", "link"])
def test_noisy_voter_mean_relaxation_is_exact(update):
    g = star_with_tail()
    m = NoisyVoter(g, noise_rate=0.15, copy_rate=1.3, update=update)
    x0 = m.initial_state(ones=[0])  # pi . x0 != 1/2 (node update: 6/20; link: 1/11)
    t = np.array([0.5, 1.5, 3.0, 6.0])
    w = m.martingale_weights()
    R = 3000
    vals = np.array([m.simulate(x0, rng=gen, t_max=6.5, t_eval=t).states @ w for gen in spawn(21, R)])
    expect = m.analytic("mean_relaxation", x0=x0, t=t)
    assert np.isclose(m.analytic("mean_relaxation", x0=x0, t=0.0), w @ x0)
    se = vals.std(axis=0, ddof=1) / np.sqrt(R)
    assert np.all(np.abs(vals.mean(axis=0) - expect) < 4 * se)


@pytest.mark.slow
def test_noisy_voter_complete_graph_stationary_law():
    N = 12
    m = NoisyVoter(complete(N), noise_rate=0.08, copy_rate=1.0)
    p = m.analytic("complete_graph_stationary")
    assert np.isclose(p.sum(), 1) and np.allclose(p, p[::-1])  # symmetric under 0 <-> 1
    assert p[0] > p[N // 2]  # small noise: mostly near consensus (Kirman's bimodal regime)
    est, se = stationary_histogram(m, N, 50.0, 3000.0, 22)
    assert np.all(np.abs(est - p) < 5 * se + 2e-3)


def test_qvoter_flip_probability():
    """Two of three in-neighbours disagree: q = 2, eps = 0.1 gives (2/3)^2 + 0.1 (1 - 4/9 - 1/9)."""
    g = StaticGraph.from_edges(4, [(1, 0), (2, 0), (3, 0)], directed=True)
    m = QVoter(g, q=2, eps=0.1)
    from unde.engines.e1_discrete import neighbour_counts
    x = np.array([0, 1, 1, 0])
    rule = m.rule()
    inv = np.array([1 / 3, 0, 0, 0])
    h = rule.hazards(np.array([0]), x, neighbour_counts(g, x, 2), inv)
    assert np.isclose(h.sum(), 4 / 9 + 0.1 * (1 - 4 / 9 - 1 / 9))
    assert rule.hazards(np.array([1]), x, neighbour_counts(g, x, 2), np.zeros(4)).sum() == 0  # isolated: frozen


def test_qvoter_complete_graph_exit_probability():
    """K_10, q = 3, eps = 0.25, three ones: probability of ending at all ones."""
    N, k, R = 10, 3, 3000
    m = QVoter(complete(N), q=3, eps=0.25)
    P = m.analytic("complete_graph_exit_probability")
    assert P[0] == 0 and np.isclose(P[-1], 1) and np.allclose(P + P[::-1], 1)  # 0 <-> 1 symmetry
    x0 = m.initial_state(ones=np.arange(k))
    wins = []
    for g in spawn(23, R):
        res = m.simulate(x0, rng=g, method="gillespie", t_max=1e6)
        assert res.meta["stop_reason"] == "absorbing"
        wins.append(res.final_state[0])
    p = P[k]
    assert abs(np.mean(wins) - p) < 4 * np.sqrt(p * (1 - p) / R)
    # q = 1, eps = 0 is the voter model: P_k = k / N
    np.testing.assert_allclose(QVoter(complete(N), q=1, eps=0.0).analytic("complete_graph_exit_probability"),
                               np.arange(N + 1) / N)


def test_qvoter_critical_noise_separates_ordered_and_disordered():
    """F'(1/2) changes sign at eps_c = (q-1)/(2^q-2). For q = 4 the flow on
    (1/2, 1) then runs all the way to consensus below eps_c (F > 0) and back
    to the disordered x = 1/2 above it (F < 0)."""
    q = 4
    eps_c = QVoter(complete(4), q=q, eps=0.1).analytic("critical_noise")
    assert np.isclose(eps_c, 3 / 14)
    xs = np.linspace(0.5, 1, 200_001)[1:-1]
    for eps, ordered in ((0.7 * eps_c, True), (1.3 * eps_c, False)):
        m = QVoter(complete(4), q=q, eps=eps)
        d = 1e-6
        slope = (m.analytic("mean_field_rhs", x=0.5 + d) - m.analytic("mean_field_rhs", x=0.5 - d)) / (2 * d)
        assert (slope > 0) == ordered
        F = m.analytic("mean_field_rhs", x=xs)
        assert np.all(F > 0) if ordered else np.all(F < 0)
        assert m.analytic("mean_field_rhs", x=1.0) == 0  # consensus is a fixed point


def test_qvoter_sequential_without_noise_reaches_consensus():
    g = StaticGraph.from_networkx(nx.erdos_renyi_graph(30, 0.25, seed=3))
    m = QVoter(g, q=2, eps=0.0)
    res = m.simulate(m.initial_state(fraction=0.5, rng=1), rng=2, n_steps=1500)
    assert m.default_method == "sequential" and res.meta["method"] == "sequential"
    assert res.final_state.min() == res.final_state.max()
    with pytest.raises(ValueError):
        QVoter(g, q=0, eps=0.1)


# =========================================================================== zealot voter
@pytest.mark.parametrize("update", ["node", "link"])
def test_zealot_voter_mean_trajectory_is_exact(update):
    """E[x(t)] from E3 matches simulation at every free node (weighted digraph)."""
    rng = np.random.default_rng(51)
    G = nx.gnp_random_graph(12, 0.35, seed=51, directed=True)
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.3, 2.0)
    g = StaticGraph.from_networkx(G)
    m = ZealotVoter(g, zealots0=[0], zealots1=[1, 2], update=update)
    x0 = m.initial_state(ones=[5, 6, 7])
    t = np.array([0.4, 1.5, 4.0])
    R = 3000
    sims = np.array([m.opinions(m.simulate(x0, rng=gen, t_max=4.5, t_eval=t).states) for gen in spawn(52, R)])
    expect = m.analytic("mean_trajectory", x0=x0, t=t)
    se = sims.std(axis=0, ddof=1) / np.sqrt(R)
    assert np.all(np.abs(sims.mean(axis=0) - expect) < 4.5 * se + 1e-9)
    # long-time limit = the stationary harmonic means
    np.testing.assert_allclose(m.analytic("mean_trajectory", x0=x0, t=500.0)[0], m.analytic("mean_opinion"),
                               atol=1e-8)


def test_zealot_voter_mean_opinion_is_harmonic():
    """On a path with a 0-zealot at one end and a 1-zealot at the other,
    E[x_i] is linear in i; a single zealot type wins everything."""
    g = StaticGraph.from_networkx(nx.path_graph(6))
    m = ZealotVoter(g, zealots0=[0], zealots1=[5])
    np.testing.assert_allclose(m.analytic("mean_opinion"), np.arange(6) / 5)
    one = ZealotVoter(g, zealots1=[2])
    np.testing.assert_allclose(one.analytic("mean_opinion"), 1.0)
    res = one.simulate(one.initial_state(ones=[]), rng=3)
    assert res.meta["stop_reason"] == "absorbing" and res["opinion1"][-1] == 6
    with pytest.raises(ValueError):
        ZealotVoter(g, zealots0=[1], zealots1=[1])
    with pytest.raises(ValueError):  # zealots must sit in their own states
        m.simulate(np.zeros(6, dtype=int), rng=1)


@pytest.mark.slow
def test_zealot_voter_complete_graph_stationary_law():
    N, Z0, Z1 = 14, 2, 3
    m = ZealotVoter(complete(N), zealots0=range(Z0), zealots1=range(Z0, Z0 + Z1))
    p = m.analytic("complete_graph_stationary")
    F = N - Z0 - Z1
    assert np.isclose(p @ np.arange(F + 1) / F, Z1 / (Z0 + Z1))  # mean = harmonic value
    hs = []
    for g in spawn(53, 10):
        res = m.simulate(m.initial_state(ones=[]), rng=g, t_max=3000.0)
        hs.append(time_average_counts(res.times, res["free1"], 50.0, 3000.0, F + 1))
    hs = np.array(hs)
    assert np.all(np.abs(hs.mean(axis=0) - p) < 5 * hs.std(axis=0, ddof=1) / np.sqrt(10) + 2e-3)


# =========================================================================== majority vote
def test_majority_vote_flip_probabilities():
    g = StaticGraph.from_edges(4, [(1, 0), (2, 0), (3, 0)], directed=True)
    from unde.engines.e1_discrete import neighbour_counts
    rule = MajorityVote(g, q=0.1).rule()
    for x, p in (([0, 1, 1, 0], 0.9), ([0, 1, 0, 0], 0.1), ([1, 1, 1, 0], 0.1), ([1, 1, 0, 0], 0.9)):
        x = np.array(x)
        assert np.isclose(rule.hazards(np.array([0]), x, neighbour_counts(g, x, 2), None).sum(), p)
    tie = StaticGraph.from_edges(3, [(1, 0), (2, 0)], directed=True)
    x = np.array([0, 1, 0])
    assert rule.hazards(np.array([0, 1]), x, neighbour_counts(tie, x, 2), None).sum(axis=1).tolist() == [0.5, 0.5]


@pytest.mark.slow
def test_majority_vote_complete_graph_stationary_law():
    N = 11
    m = MajorityVote(complete(N), q=0.2)
    p = m.analytic("complete_graph_stationary")
    est, se = stationary_histogram(m, N, 50.0, 3000.0, 54)
    assert np.all(np.abs(est - p) < 5 * se + 2e-3)


def test_majority_vote_large_complete_graph_orders_at_mean_field_value():
    q, N = 0.15, 2000
    m = MajorityVote(complete(N), q=q)
    p = m.analytic("complete_graph_stationary")
    mode = np.argmax(p[N // 2:]) + N // 2
    assert abs(2 * mode / N - 1 - m.analytic("mean_field_order")) < 0.01
    assert MajorityVote(complete(5), q=0.6).analytic("mean_field_order") == 0.0


def test_majority_vote_sequential_without_noise_freezes():
    g = StaticGraph.from_networkx(nx.random_regular_graph(3, 40, seed=2))
    m = MajorityVote(g, q=0.0)
    res = m.simulate(m.initial_state(fraction=0.5, rng=1), rng=2, n_steps=200)
    assert res.meta["method"] == "sequential"
    assert np.all(res["opinion0"] + res["opinion1"] == 40)
