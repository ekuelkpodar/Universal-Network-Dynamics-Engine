"""Cross-checks taken from the workbook's Relations tab.

Each test first asserts that the relation it checks is listed in the
workbook, so the tests stay tied to the spec. References for models that are
not implemented yet (PM-074 bond percolation, PM-018 triggering model, PM-027
random walk) are computed here independently: by exact enumeration, networkx
reachability, or direct Monte Carlo.
"""

import itertools

import networkx as nx
import numpy as np
import pytest

from unde.core import spawn
from unde.models import (
    DeGroot, IndependentCascade, LaplacianDiffusion, LinearThreshold,
    RandomWalkWithRestart, WattsCascade,
)
from unde.substrates import StaticGraph


def assert_relation(registry, src, rel, dst):
    found = [(r.source, r.relation, r.target) for r in registry.relations_of(src)]
    assert (src, rel, dst) in found, f"{src} {rel} {dst} not in Relations tab: {found}"


# ------------------------------------------------- PM-015 maps to PM-074
def test_ic_with_live_edges_equals_percolation_reachability(registry):
    """Coupled: with the same arc coins, IC activates exactly the set reachable
    from the seeds in the percolated (live-arc) graph."""
    assert_relation(registry, "PM-015", "maps to", "PM-074")
    G = nx.gnp_random_graph(300, 0.02, seed=4, directed=True)
    g = StaticGraph.from_networkx(G)
    m = IndependentCascade(g, p=0.45)
    A = g.adjacency()
    rows = np.repeat(np.arange(g.n_nodes), np.diff(A.indptr))
    for gen in spawn(0, 25):
        live = m.sample_live_edges(gen)
        seeds = gen.choice(300, 3, replace=False)
        H = nx.DiGraph()
        H.add_nodes_from(range(300))
        H.add_edges_from(zip(rows[live].tolist(), A.indices[live].tolist()))
        reach = set(seeds.tolist()).union(*(nx.descendants(H, int(s)) for s in seeds))
        res = m.simulate(m.initial_state(seeds=seeds), live_edges=live)
        assert set(np.flatnonzero(res.final_state)) == reach


def test_ic_distribution_equals_bond_percolation_cluster(registry):
    """Uncoupled, undirected: P(node active) under IC equals the exact
    probability that it lies in the seed's cluster under bond percolation
    (one coin per undirected edge), computed by enumerating all 2^m edge states."""
    assert_relation(registry, "PM-015", "maps to", "PM-074")
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5), (5, 6)])
    p, seed = 0.55, 0
    edges = list(G.edges)
    exact = np.zeros(G.number_of_nodes())
    for keep in itertools.product([0, 1], repeat=len(edges)):
        prob = np.prod([p if k else 1 - p for k in keep])
        H = nx.Graph()
        H.add_nodes_from(G)
        H.add_edges_from(e for e, k in zip(edges, keep) if k)
        for v in nx.node_connected_component(H, seed):
            exact[v] += prob
    m = IndependentCascade(StaticGraph.from_networkx(G), p=p)
    x0 = m.initial_state(seeds=[seed])
    R = 20_000
    freq = np.mean([m.simulate(x0, rng=g).final_state for g in spawn(1, R)], axis=0)
    se = np.sqrt(exact * (1 - exact) / R)
    assert np.all(np.abs(freq - exact) <= 4.5 * se + 1e-12), (freq, exact)


# ------------------------------------------------- PM-018 generalizes PM-019
def test_lt_distribution_equals_live_edge_triggering_model(registry):
    """Kempe et al. 2003, Thm 2.5: LT with U(0,1] thresholds has the same
    final-set distribution as the live-edge model in which each node keeps at
    most one incoming arc, arc u->v with probability w_uv. Exact by enumeration."""
    assert_relation(registry, "PM-018", "generalizes", "PM-019")
    G = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 3), (1, 3), (3, 4), (2, 4), (4, 1)])
    rng = np.random.default_rng(3)
    for v in G:
        preds = list(G.predecessors(v))
        w = rng.dirichlet(np.ones(len(preds) + 1))[: len(preds)]  # sum < 1
        for u, wu in zip(preds, w):
            G[u][v]["weight"] = wu
    seed = 0
    choices = [[(None, 1 - sum(G[u][v]["weight"] for u in G.predecessors(v)))]
               + [(u, G[u][v]["weight"]) for u in G.predecessors(v)] for v in G]
    exact = np.zeros(5)
    for pick in itertools.product(*choices):
        prob = np.prod([q for _, q in pick])
        H = nx.DiGraph()
        H.add_nodes_from(G)
        H.add_edges_from((u, v) for v, (u, _) in zip(G, pick) if u is not None)
        for x in {seed} | nx.descendants(H, seed):
            exact[x] += prob
    m = LinearThreshold(StaticGraph.from_networkx(G, nodelist=range(5)), weights="graph")
    x0 = m.initial_state(seeds=[seed])
    R = 20_000
    freq = np.mean([m.simulate(x0, rng=g).final_state for g in spawn(2, R)], axis=0)
    se = np.sqrt(exact * (1 - exact) / R)
    assert np.all(np.abs(freq - exact) <= 4.5 * se + 1e-12), (freq, exact)


# ------------------------------------------------- PM-020 special case of PM-019
@pytest.mark.parametrize("seed", range(5))
def test_watts_equals_lt_with_inverse_degree_weights(registry, seed):
    """Watts with thresholds phi equals LT with w_uv = 1/k_v and the same fixed
    thresholds. (Holds for fixed thresholds; Kempe's LT draws them U(0,1].)"""
    assert_relation(registry, "PM-020", "special case of", "PM-019")
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(400, 0.015, seed=seed, directed=bool(seed % 2))
    g = StaticGraph.from_networkx(G)
    phi = rng.choice([0.1, 0.2, 0.25, 1 / 3, 0.5], size=400)
    seeds = rng.choice(400, 4, replace=False)
    w = WattsCascade(g, phi=phi).simulate(np.isin(np.arange(400), seeds))
    lt = LinearThreshold(g, weights="uniform").simulate(np.isin(np.arange(400), seeds), thresholds=phi)
    np.testing.assert_array_equal(w.final_state, lt.final_state)
    np.testing.assert_array_equal(w.meta["activation_step"], lt.meta["activation_step"])


# ------------------------------------------------- PM-046 discrete-time form of PM-031
@pytest.mark.parametrize("directed", [False, True])
def test_degroot_step_is_euler_step_of_laplacian_diffusion(registry, directed):
    """With W = I - eps L (consensus Laplacian), one DeGroot step is exactly
    one explicit-Euler step of Laplacian dynamics with dt = eps, and n steps
    approach the continuous solution at t = n eps with O(eps) error."""
    assert_relation(registry, "PM-046", "discrete-time form of", "PM-031")
    G = nx.gnp_random_graph(30, 0.15, seed=7, directed=directed)
    if directed:
        G = G.subgraph(max(nx.strongly_connected_components(G), key=len)).copy()
    else:
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    g = StaticGraph.from_networkx(G)
    lap = LaplacianDiffusion(g, convention="consensus")
    L = lap.L.toarray()
    dmax = g.out_degree(weighted=True).max()
    x0 = np.random.default_rng(0).normal(size=g.n_nodes)
    errs = []
    for eps in (0.5 / dmax, 0.25 / dmax, 0.125 / dmax):
        W = np.eye(g.n_nodes) - eps * L
        assert (W >= -1e-15).all()
        dg = DeGroot.from_trust_matrix(W)
        one = dg.simulate(x0, n_iter=1).final_state
        np.testing.assert_allclose(one, x0 + eps * (lap.generator() @ x0), rtol=1e-12, atol=1e-12)
        T = 2.0
        n = int(round(T / eps))
        errs.append(np.abs(dg.simulate(x0, n_iter=n).final_state - lap.simulate(x0, times=[n * eps]).final_state).max())
    assert errs[0] > errs[1] > errs[2]
    assert 1.6 < errs[0] / errs[1] < 2.4 and 1.6 < errs[1] / errs[2] < 2.4  # first order


# ------------------------------------------------- PM-029 generalizes PM-027
def test_rwr_zero_restart_limit_is_random_walk_stationary(registry):
    """As r -> 0, RWR scores tend to the simple random walk's stationary
    distribution, degree / 2m on a connected undirected graph."""
    assert_relation(registry, "PM-029", "generalizes", "PM-027")
    G = nx.connected_watts_strogatz_graph(50, 4, 0.3, seed=2)
    g = StaticGraph.from_networkx(G)
    deg = g.out_degree().astype(float)
    target = deg / deg.sum()
    errs = [np.abs(RandomWalkWithRestart(g, restart=r, seeds=[0]).analytic("stationary") - target).max()
            for r in (1e-2, 1e-4, 1e-6)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-5


# ------------------------------------------------- PM-031 generator of PM-027
def test_laplacian_diffusion_is_continuous_time_walk_distribution(registry):
    """Diffusion of a unit mass equals the occupation distribution of a
    continuous-time random walk (rate A[i,j] to jump i -> j), checked against
    direct Monte Carlo of independent walkers."""
    assert_relation(registry, "PM-031", "generator of", "PM-027")
    G = nx.DiGraph()
    rng = np.random.default_rng(5)
    for u, v in [(0, 1), (1, 2), (2, 0), (1, 3), (3, 0), (2, 3)]:
        G.add_edge(u, v, weight=rng.uniform(0.5, 2.0))
    g = StaticGraph.from_networkx(G, nodelist=range(4))
    t, R = 1.3, 20_000
    x_t = LaplacianDiffusion(g).simulate(np.eye(4)[0], times=[t]).final_state
    A = g.adjacency().toarray()
    out = A.sum(axis=1)
    ends = np.zeros(4)
    for _ in range(R):
        node, clock = 0, rng.exponential(1 / out[0])
        while clock < t:
            node = rng.choice(4, p=A[node] / out[node])
            clock += rng.exponential(1 / out[node])
        ends[node] += 1
    freq = ends / R
    se = np.sqrt(x_t * (1 - x_t) / R)
    assert np.all(np.abs(freq - x_t) <= 4.5 * se), (freq, x_t)
