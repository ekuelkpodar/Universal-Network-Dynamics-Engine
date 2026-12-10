"""PM-015 Independent Cascade, PM-019 Linear Threshold, PM-020 Watts cascade."""

import itertools

import networkx as nx
import numpy as np
import pytest
from scipy.special import gammaln

from unde.core import spawn
from unde.models import IndependentCascade, LinearThreshold, WattsCascade
from unde.substrates import StaticGraph


def random_digraph(n=120, p=0.03, seed=0):
    return nx.gnp_random_graph(n, p, seed=seed, directed=True)


# =========================================================================== IC
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ic_p1_activates_exactly_the_reachable_set(seed):
    G = random_digraph(seed=seed)
    m = IndependentCascade(StaticGraph.from_networkx(G), p=1.0)
    seeds = [0, 7, 42]
    res = m.simulate(m.initial_state(seeds=seeds), rng=seed)
    reach = set(seeds).union(*(nx.descendants(G, s) for s in seeds))
    assert set(np.flatnonzero(res.final_state)) == reach
    # activation step = hop distance from the seed set
    dist = nx.multi_source_dijkstra_path_length(G, set(seeds), weight=lambda u, v, d: 1)
    assert all(res.meta["activation_step"][v] == d for v, d in dist.items())


def test_ic_p0_activates_only_seeds():
    G = nx.complete_graph(30)
    m = IndependentCascade(StaticGraph.from_networkx(G), p=0.0)
    res = m.simulate(m.initial_state(seeds=[3, 4]), rng=0)
    assert np.flatnonzero(res.final_state).tolist() == [3, 4]
    assert res.meta["n_steps"] == 0


def test_ic_single_hop_probability():
    # star: centre seed, each leaf activated independently with probability p
    k, p, R = 10, 0.3, 4000
    m = IndependentCascade(StaticGraph.from_networkx(nx.star_graph(k)), p=p)
    x0 = m.initial_state(seeds=[0])
    acts = np.array([m.simulate(x0, rng=g).final_state[1:].sum() for g in spawn(0, R)])
    assert abs(acts.mean() - k * p) < 4 * np.sqrt(k * p * (1 - p) / R)
    assert abs(acts.var() - k * p * (1 - p)) < 0.15 * k * p * (1 - p)


def test_ic_probability_specs():
    G = nx.DiGraph([(0, 2), (1, 2), (2, 3)])
    G[0][2]["weight"] = 0.25
    G[1][2]["weight"] = 0.5
    G[2][3]["weight"] = 1.0
    g = StaticGraph.from_networkx(G)
    A = g.adjacency()
    wc = IndependentCascade(g, p="weighted_cascade")
    np.testing.assert_allclose(wc.p_arc, 1.0 / g.in_degree()[A.indices])
    np.testing.assert_allclose(IndependentCascade(g, p="weights").p_arc, A.data)
    with pytest.raises(ValueError):
        IndependentCascade(g, p=1.5)
    with pytest.raises(ValueError):
        IndependentCascade(g, p=np.ones(2))
    with pytest.raises(TypeError, match="rng"):
        wc.simulate(wc.initial_state(seeds=[0]))


def test_ic_reproducible():
    m = IndependentCascade(StaticGraph.from_networkx(random_digraph(seed=5)), p=0.4)
    x0 = m.initial_state(seeds=[0, 1, 2])
    a = m.simulate(x0, rng=123).final_state
    b = m.simulate(x0, rng=123).final_state
    np.testing.assert_array_equal(a, b)


# =========================================================================== LT
@pytest.mark.parametrize("weights", ["uniform", "graph"])
def test_lt_thresholds_above_one_never_spread(weights):
    G = nx.gnp_random_graph(200, 0.05, seed=1, directed=True)
    rng = np.random.default_rng(0)
    for u, v in G.edges:
        G[u][v]["weight"] = 1.0 / G.in_degree(v)  # incoming weights sum to exactly 1
    m = LinearThreshold(StaticGraph.from_networkx(G), weights=weights)
    seeds = m.initial_state(fraction=0.5, rng=rng)  # even half the network active
    for _ in range(20):
        theta = 1.0 + 1e-9 + rng.random(200)
        res = m.simulate(seeds, thresholds=theta)
        np.testing.assert_array_equal(res.final_state, seeds)


def test_lt_directed_path_activation_probability():
    # 0 -> 1 -> 2 -> 3 with weight w: node d is active iff theta_1..theta_d <= w, prob w^d
    w, R = 0.6, 6000
    G = nx.DiGraph()
    nx.add_path(G, range(4), weight=w)
    m = LinearThreshold(StaticGraph.from_networkx(G), weights="graph")
    x0 = m.initial_state(seeds=[0])
    acts = np.array([m.simulate(x0, rng=g).final_state for g in spawn(1, R)])
    for d in (1, 2, 3):
        p = w**d
        assert abs(acts[:, d].mean() - p) < 4 * np.sqrt(p * (1 - p) / R)


def test_lt_weight_constraint_enforced():
    G = nx.DiGraph([(0, 2), (1, 2)])
    G[0][2]["weight"] = G[1][2]["weight"] = 0.6
    with pytest.raises(ValueError, match="incoming weight <= 1"):
        LinearThreshold(StaticGraph.from_networkx(G), weights="graph")


def test_lt_fixed_thresholds_deterministic_and_validated():
    g = StaticGraph.from_networkx(nx.path_graph(5))
    m = LinearThreshold(g)
    theta = np.array([1, 0.5, 0.5, 0.6, 1.0])
    res = m.simulate(m.initial_state(seeds=[0]), thresholds=theta)
    # node1 gets 1/2 >= 0.5; node2 gets 1/2 >= 0.5; node3 gets 1/2 < 0.6
    assert np.flatnonzero(res.final_state).tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        m.simulate(m.initial_state(seeds=[0]), thresholds=np.zeros(5))
    with pytest.raises(TypeError, match="rng"):
        m.simulate(m.initial_state(seeds=[0]))


# =========================================================================== Watts
def naive_threshold_cascade(G, seeds, phi):
    """Independent brute-force reference: activate any node whose active
    neighbour fraction is >= phi until nothing changes."""
    active = set(seeds)
    changed = True
    while changed:
        changed = False
        for v in G.nodes:
            if v in active:
                continue
            nb = list(G.predecessors(v)) if G.is_directed() else list(G.neighbors(v))
            if nb and sum(u in active for u in nb) >= phi[v] * len(nb) - 1e-12:
                active.add(v)
                changed = True
    return active


@pytest.mark.parametrize("seed", range(4))
def test_watts_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(150, 0.04, seed=seed)
    phi = rng.uniform(0.05, 0.4, 150)
    m = WattsCascade(StaticGraph.from_networkx(G), phi=phi)
    seeds = rng.choice(150, 3, replace=False)
    res = m.simulate(m.initial_state(seeds=seeds))
    assert set(np.flatnonzero(res.final_state)) == naive_threshold_cascade(G, seeds, phi)


def test_watts_ring_threshold_one_half():
    # every node on a cycle has 2 neighbours: phi <= 1/2 spreads everywhere, phi > 1/2 nowhere
    g = StaticGraph.from_networkx(nx.cycle_graph(50))
    for phi, size in ((0.5, 50), (0.5 + 1e-6, 1)):
        m = WattsCascade(g, phi=phi)
        assert m.simulate(m.initial_state(seeds=[0])).final_state.sum() == size


def test_watts_sampled_thresholds_need_rng():
    g = StaticGraph.from_networkx(nx.cycle_graph(10))
    m = WattsCascade(g, phi=lambda rng, n: rng.uniform(0.1, 0.3, n))
    with pytest.raises(TypeError, match="rng"):
        m.simulate(m.initial_state(seeds=[0]))
    a = m.simulate(m.initial_state(seeds=[0]), rng=3)
    b = m.simulate(m.initial_state(seeds=[0]), rng=3)
    np.testing.assert_array_equal(a.meta["phi"], b.meta["phi"])
    with pytest.raises(ValueError):
        WattsCascade(g, phi=0.0)


def poisson(z, kmax=80):
    k = np.arange(kmax)
    return np.exp(k * np.log(z) - z - gammaln(k + 1))


def test_watts_cascade_condition_window():
    """Watts (2002) eq. 4 for Poisson degrees and phi = 0.18: inside the window
    for z ~ 2-5, outside below the percolation point and at z = 8."""
    g = StaticGraph.from_networkx(nx.path_graph(3))
    m = WattsCascade(g, phi=0.18)
    cond = {z: m.analytic("cascade_condition", degree_distribution=poisson(z), phi=0.18)
            for z in (0.5, 2.0, 4.0, 8.0)}
    assert cond[0.5] < 1 and cond[2.0] > 1 and cond[4.0] > 1 and cond[8.0] < 1


@pytest.mark.slow
@pytest.mark.parametrize("z", [2.0, 3.0])
def test_watts_global_cascade_frequency_matches_theory(z):
    """Fraction of single random seeds that trigger a global cascade (> 5% of
    N) on ER graphs, against the extended-vulnerable-cluster prediction S_e."""
    N, n_graphs, n_seeds = 10_000, 4, 250
    hits, preds = [], []
    for g in spawn(int(z * 10), n_graphs):
        G = nx.fast_gnp_random_graph(N, z / (N - 1), seed=int(g.integers(1 << 31)))
        m = WattsCascade(StaticGraph.from_networkx(G), phi=0.18)
        preds.append(m.analytic("global_cascade_probability"))
        for s in g.choice(N, n_seeds, replace=False):
            hits.append(m.simulate(m.initial_state(seeds=[s])).final_state.mean() > 0.05)
    p_theory = m.analytic("global_cascade_probability", degree_distribution=poisson(z), phi=0.18)
    assert abs(np.mean(preds) - p_theory) < 0.01  # empirical-degree vs Poisson prediction
    se = np.sqrt(p_theory * (1 - p_theory) / len(hits))
    assert abs(np.mean(hits) - p_theory) < 4 * se


@pytest.mark.slow
def test_watts_no_global_cascades_outside_window():
    N, z = 10_000, 8.0
    G = nx.fast_gnp_random_graph(N, z / (N - 1), seed=11)
    m = WattsCascade(StaticGraph.from_networkx(G), phi=0.18)
    assert m.analytic("global_cascade_probability") < 1e-6
    rng = np.random.default_rng(0)
    sizes = [m.simulate(m.initial_state(seeds=[s])).final_state.mean() for s in rng.choice(N, 300, replace=False)]
    assert max(sizes) < 0.05
