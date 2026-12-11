"""PM-027 random walk, PM-166 maximal entropy random walk, PM-167 non-backtracking walk,
PM-030 Levy walk, PM-028 continuous-time random walk, PM-204 extreme events."""

import itertools

import networkx as nx
import numpy as np
import pytest

from scipy import linalg, stats

from unde.models import (
    ContinuousTimeRandomWalk, ExtremeEventsOfWalkers, LevyWalk, MaximalEntropyRandomWalk, NonBacktrackingWalk,
    RandomWalk,
)
from unde.substrates import StaticGraph


def weighted_digraph():
    rng = np.random.default_rng(61)
    while True:
        G = nx.gnp_random_graph(9, 0.35, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.2, 3.0)
    return StaticGraph.from_networkx(G)


def lollipop():
    """A clique with a tail: very uneven degrees and a dead end."""
    return StaticGraph.from_networkx(nx.lollipop_graph(5, 4))


def assert_empirical(positions, p, n):
    """Occupancy of independent walkers within 4.5 binomial SE of ``p``."""
    W = positions.size
    freq = np.bincount(positions, minlength=n) / W
    assert np.all(np.abs(freq - p) < 4.5 * np.sqrt(p * (1 - p) / W) + 1e-12)


# =========================================================================== PM-027
def test_random_walk_samples_follow_the_exact_distribution():
    g = weighted_digraph()
    m = RandomWalk(g, laziness=0.2)
    P = m.transition_matrix().toarray()
    assert np.allclose(P.sum(axis=1), 1)
    x0 = np.zeros(g.n_nodes)
    x0[0] = 1
    dist = m.analytic("distribution", x0=x0, t=[1, 3, 7])
    np.testing.assert_allclose(dist[1], x0 @ np.linalg.matrix_power(P, 3), atol=1e-14)
    res = m.simulate(m.initial_state(node=0, n_walkers=40_000), n_steps=7, rng=1)
    for k, t in enumerate([1, 3, 7]):
        assert_empirical(res.states[t], dist[k], g.n_nodes)


def test_random_walk_stationary_hitting_and_return_times():
    g = lollipop()
    m = RandomWalk(g)
    deg = g.out_degree()
    np.testing.assert_allclose(m.analytic("stationary"), deg / deg.sum(), atol=1e-12)
    np.testing.assert_allclose(m.analytic("return_time"), deg.sum() / deg)
    target = g.n_nodes - 1  # end of the tail
    h = m.analytic("hitting_time", target=target)
    assert h[target] == 0
    # path part: from the clique end, hitting the tail end is gambler's-ruin-like; check by Monte Carlo
    R, start = 4000, 0
    paths = m.simulate(m.initial_state(node=start, n_walkers=R), n_steps=4000, rng=2).states
    hit = np.argmax(paths == target, axis=0)
    assert np.all(paths[hit, np.arange(R)] == target)
    assert abs(hit.mean() - h[start]) < 4 * hit.std(ddof=1) / np.sqrt(R)


def test_random_walk_absorbs_at_dangling_nodes():
    g = StaticGraph.from_edges(3, [(0, 1), (1, 2)], directed=True)
    m = RandomWalk(g)
    np.testing.assert_allclose(m.analytic("distribution", x0=[1, 0, 0], t=5)[0], [0, 0, 1])
    assert m.params["n_absorbing"] == 1


# =========================================================================== PM-166
def test_merw_paths_of_equal_length_are_equally_likely():
    g = lollipop()
    m = MaximalEntropyRandomWalk(g)
    P = m.transition_matrix().toarray()
    A = g.adjacency().toarray()
    assert np.allclose(P.sum(axis=1), 1)
    for i, j in ((0, 8), (2, 3), (6, 6)):
        probs = []
        for mid in itertools.product(range(g.n_nodes), repeat=2):
            path = (i, *mid, j)
            if all(A[a, b] for a, b in zip(path, path[1:])):
                probs.append(np.prod([P[a, b] for a, b in zip(path, path[1:])]))
        if probs:
            np.testing.assert_allclose(probs, m.psi[j] / (m.lam ** 3 * m.psi[i]), rtol=1e-10)


def test_merw_stationary_and_entropy():
    g = lollipop()
    m = MaximalEntropyRandomWalk(g)
    pi = m.analytic("stationary")
    np.testing.assert_allclose(pi @ m.transition_matrix().toarray(), pi, atol=1e-14)
    assert np.isclose(m.analytic("entropy_rate"), m.analytic("max_entropy_rate"), atol=1e-12)
    # the simple random walk has a lower entropy rate on an irregular graph
    P = RandomWalk(g).transition_matrix().toarray()
    deg = g.out_degree()
    with np.errstate(divide="ignore", invalid="ignore"):
        h_srw = -np.nansum((deg / deg.sum())[:, None] * P * np.log(P))
    assert h_srw < m.analytic("entropy_rate") - 0.05
    # localisation: MERW puts more weight on the clique than the degree law does
    assert pi[:5].sum() > (deg / deg.sum())[:5].sum()
    res = m.simulate(m.initial_state(distribution=pi, n_walkers=40_000, rng=3), n_steps=5, rng=4)
    assert_empirical(res.final_state, pi, g.n_nodes)


def test_merw_needs_connected_undirected():
    with pytest.raises(ValueError):
        MaximalEntropyRandomWalk(StaticGraph.from_edges(3, [(0, 1)], directed=False))
    with pytest.raises(ValueError):
        MaximalEntropyRandomWalk(StaticGraph.from_edges(2, [(0, 1)], directed=True))


# =========================================================================== PM-167
def test_nbrw_never_backtracks_except_at_dead_ends():
    g = lollipop()
    m = NonBacktrackingWalk(g)
    res = m.simulate(m.initial_state(node=0, n_walkers=500, rng=5), n_steps=60, rng=6)
    x = res.states
    back = x[2:] == x[:-2]
    deg = g.out_degree()
    assert np.all(deg[x[1:-1][back]] == 1)  # backtracking only at the degree-1 end
    assert back.any()  # and it does happen there
    arcs = m.arcs()[res.meta["arcs"]]
    np.testing.assert_array_equal(arcs[:, :, 1], x)
    np.testing.assert_array_equal(arcs[1:, :, 0], x[:-1])


def test_nbrw_ihara_bass_spectrum_on_regular_graph():
    g = StaticGraph.from_networkx(nx.random_regular_graph(3, 12, seed=7))
    m = NonBacktrackingWalk(g)
    B = m.transition_matrix().toarray() * 2  # d - 1 = 2
    ev = np.linalg.eigvals(B)
    pred = m.analytic("hashimoto_spectrum")
    key = lambda z: (np.round(z.real, 8), np.round(z.imag, 8))  # noqa: E731
    np.testing.assert_allclose(sorted(ev, key=key), sorted(pred, key=key), atol=1e-7)
    # Alon et al.: the NBRW's second eigenvalue modulus is below the simple walk's
    srw = np.sort(np.abs(np.linalg.eigvalsh(RandomWalk(g).transition_matrix().toarray())))[-2]
    nb = np.sort(np.abs(ev))[-2] / 2
    assert nb < srw


def test_nbrw_stationary_is_uniform_on_arcs():
    g = StaticGraph.from_networkx(nx.petersen_graph())
    m = NonBacktrackingWalk(g)
    pa = m.analytic("arc_stationary")
    np.testing.assert_allclose(pa, 1 / pa.size)
    G = nx.barbell_graph(4, 2)  # min degree 2, irregular
    gb = StaticGraph.from_networkx(G)
    mb = NonBacktrackingWalk(gb)
    deg = gb.out_degree()
    np.testing.assert_allclose(mb.analytic("stationary"), deg / deg.sum(), atol=1e-12)
    start = mb.initial_state(arcs=[[0, 1]] * 30_000)
    res = mb.simulate(start, n_steps=200, rng=8)
    assert_empirical(res.final_state, deg / deg.sum(), gb.n_nodes)


# =========================================================================== PM-030
def test_levy_walk_limits_and_stationary_law():
    g = lollipop()
    n = g.n_nodes
    srw = RandomWalk(g).transition_matrix().toarray()
    np.testing.assert_allclose(LevyWalk(g, alpha=80.0).transition_matrix().toarray(), srw, atol=1e-15)
    np.testing.assert_allclose(LevyWalk(g, alpha=0.0).transition_matrix().toarray(),
                               (np.ones((n, n)) - np.eye(n)) / (n - 1), atol=1e-15)
    m = LevyWalk(g, alpha=1.5)
    d = np.asarray(nx.floyd_warshall_numpy(nx.lollipop_graph(5, 4)))
    P = m.transition_matrix().toarray()
    i, j, k = 0, 8, 5
    assert np.isclose(P[i, j] / P[i, k], (d[i, j] / d[i, k]) ** -1.5)
    pi = m.analytic("stationary")
    np.testing.assert_allclose(pi @ P, pi, atol=1e-14)
    res = m.simulate(m.initial_state(distribution=pi, n_walkers=40_000, rng=9), n_steps=3, rng=10)
    assert_empirical(res.final_state, pi, n)
    # long-range hops shorten the trip down the tail
    tgt = n - 1
    assert m.analytic("hitting_time", target=tgt)[0] < RandomWalk(g).analytic("hitting_time", target=tgt)[0]


# =========================================================================== PM-028
def test_ctrw_with_exponential_waiting_is_the_markov_walk():
    g = weighted_digraph()
    m = ContinuousTimeRandomWalk(g)
    P = m.transition_matrix().toarray()
    x0 = np.eye(g.n_nodes)[0]
    for t in (0.4, 2.5):
        np.testing.assert_allclose(m.analytic("distribution", x0=x0, t=t)[0], linalg.expm(t * (P.T - np.eye(len(P)))) @ x0,
                                   atol=1e-13)


def test_ctrw_gamma_waiting_samples_match_the_exact_law():
    g = lollipop()
    m = ContinuousTimeRandomWalk(g, waiting=stats.gamma(2.0, scale=0.5))
    t = np.array([0.7, 3.0])
    W = 40_000
    res = m.simulate(m.initial_state(node=0, n_walkers=W), times=t, rng=11)
    dist = m.analytic("distribution", x0=np.eye(g.n_nodes)[0], t=t)
    for k in range(2):
        assert_empirical(res.states[k], dist[k], g.n_nodes)
    pn = m.jump_count_law(3.0)
    mean_jumps = pn @ np.arange(pn.size)
    nj = res.meta["n_jumps"][1]
    assert abs(nj.mean() - mean_jumps) < 4 * nj.std(ddof=1) / np.sqrt(W)
    assert np.isclose(m.jump_count_law(0.7)[0], stats.gamma(2.0, scale=0.5).sf(0.7))
    with pytest.raises(ValueError):
        ContinuousTimeRandomWalk(g, waiting=stats.lognorm(1.0)).jump_count_law(1.0)


# =========================================================================== PM-204
def test_extreme_events_frequency_matches_binomial_tail():
    g = StaticGraph.from_networkx(nx.lollipop_graph(4, 3))
    m = ExtremeEventsOfWalkers(g, laziness=0.3)
    W, mth = 25, 1.5
    p_ext = m.analytic("extreme_probability", n_walkers=W, m=mth)
    deg = g.out_degree()
    np.testing.assert_allclose(m.analytic("mean_load", n_walkers=W), W * deg / deg.sum())
    q = m.analytic("threshold", n_walkers=W, m=mth)
    np.testing.assert_allclose(p_ext, stats.binom.sf(np.floor(q), W, deg / deg.sum()))
    pi = m.analytic("stationary")
    res = m.simulate(m.initial_state(distribution=pi, n_walkers=W, rng=12), n_steps=60_000, rng=13, m=mth)
    ext = res["extreme"][1:]
    b = np.array([x.mean(axis=0) for x in np.array_split(ext, 30)])
    se = b.std(axis=0, ddof=1) / np.sqrt(30)
    assert np.all(np.abs(b.mean(axis=0) - p_ext) < 4.5 * se + 2e-3)
    np.testing.assert_array_equal(res["load"].sum(axis=1), W)
