"""Cross-checks taken from the workbook's Relations tab.

Each test first asserts that the relation it checks is listed in the
workbook, so the tests stay tied to the spec. References for models that are
not implemented yet (PM-074 bond percolation, PM-018 triggering model, PM-027
random walk, PM-084 branching) are computed here independently: by exact enumeration, networkx
reachability, or direct Monte Carlo.
"""

import itertools

import networkx as nx
import numpy as np
import pytest
from scipy import sparse as _sp
from scipy import stats as _stats
from scipy.integrate import solve_ivp

from unde.core import spawn
from unde.core.events import EventHistory
from unde.core.kernels import ExponentialKernel, PowerLawKernel
from unde.models import (
    SIR, DeGroot, FriedkinJohnsen, Hawkes, HawkesN, IndependentCascade, LaplacianDiffusion,
    InoperabilityIO, IsingGlauber, Leontief, LinearThreshold, LogitResponse, NoisyVoter, RandomWalk,
    SignedConsensus, QVoter, RandomWalkWithRestart, SwingEquation, Voter, WattsCascade,
)
from unde.engines.e1_discrete import _inv_strength, neighbour_counts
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


def test_friedkin_johnsen_without_stubbornness_is_degroot(registry):
    """PM-047 generalizes PM-046 (zero attachment to initial beliefs): with
    susceptibility 1 every iterate equals DeGroot's (to rounding); as the uniform
    susceptibility lambda -> 1 the FJ equilibrium tends to the DeGroot
    consensus pi . x0 at first order in (1 - lambda)."""
    assert_relation(registry, "PM-047", "generalizes", "PM-046")
    rng = np.random.default_rng(6)
    while True:
        G = nx.gnp_random_graph(12, 0.3, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G) and nx.is_aperiodic(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.5, 2.0)
    g = StaticGraph.from_networkx(G)
    x0 = rng.normal(size=g.n_nodes)
    fj, dg = FriedkinJohnsen(g, susceptibility=1.0), DeGroot(g)
    a = fj.simulate(x0, n_iter=40, record=True).states
    b = dg.simulate(x0, n_iter=40, record=True).states
    np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-15)  # equal up to summation order
    consensus = dg.analytic("consensus", x0=x0)
    errs = np.array([np.abs(FriedkinJohnsen(g, susceptibility=1 - d).analytic("equilibrium", x0=x0) - consensus).max()
                     for d in (1e-2, 1e-3, 1e-4)])
    ratios = errs[:-1] / errs[1:]
    assert np.all(np.abs(ratios - 10) < 0.5), (errs, ratios)


# =========================================================================== E5


def hawkes_oakes_cluster_counts(mu, K, kernel, T, rng):
    """Independent reference: the Hawkes-Oakes (1974) cluster representation.
    Immigrants arrive as Poisson(mu_i) on each stream; every event on stream j
    has Poisson(K[i, j]) children on stream i, each after a delay drawn from
    the kernel. Returns event counts in [0, T] per stream."""
    n = len(mu)
    counts = np.zeros(n, dtype=int)
    gen_t, gen_s = [], []
    for i in range(n):
        m = rng.poisson(mu[i] * T)
        gen_t.append(rng.uniform(0, T, m))
        gen_s.append(np.full(m, i))
    t, s = np.concatenate(gen_t), np.concatenate(gen_s)
    while t.size:
        counts += np.bincount(s, minlength=n)
        nt, ns = [], []
        for i in range(n):
            k = rng.poisson(K[i, s])               # children on stream i of each parent
            parents = np.repeat(t, k)
            child = parents + kernel.sample(rng, parents.size)
            keep = child <= T
            nt.append(child[keep])
            ns.append(np.full(keep.sum(), i))
        t, s = np.concatenate(nt), np.concatenate(ns)
    return counts


@pytest.mark.parametrize("case", ["univariate-powerlaw", "network-exponential"])
def test_hawkes_thinning_matches_cluster_representation(registry, case):
    """PM-094 'equivalent to' PM-084: the Hawkes process is a branching process
    with immigration. Event-count distributions from Ogata thinning and from
    the cluster construction must agree."""
    assert_relation(registry, "PM-094", "equivalent to", "PM-084")
    if case == "univariate-powerlaw":
        h = Hawkes.univariate(mu=0.7, alpha=0.55, kernel=PowerLawKernel(c=0.3, p=2.2))
    else:
        G = nx.gnp_random_graph(4, 0.6, seed=2, directed=True)
        G.add_edges_from((v, v) for v in range(4))
        h = Hawkes(StaticGraph.from_networkx(G, nodelist=range(4)), mu=[0.3, 0.1, 0.5, 0.2],
                   alpha=0.2, kernel=ExponentialKernel(1.2))
    T, R = 30.0, 2000
    K = h.K.toarray()
    thin = np.array([h.simulate(h.initial_state(), T=T, rng=g).final_state for g in spawn(30, R)])
    clus = np.array([hawkes_oakes_cluster_counts(h.mu, K, h.kernel, T, g) for g in spawn(31, R)])
    for i in range(h.n):
        se = np.sqrt(thin[:, i].var(ddof=1) / R + clus[:, i].var(ddof=1) / R)
        assert abs(thin[:, i].mean() - clus[:, i].mean()) < 4 * se
        assert _stats.ks_2samp(thin[:, i], clus[:, i]).pvalue > 1e-3


def test_hawkesn_likelihood_tends_to_hawkes_as_population_grows(registry):
    """PM-146 'reduces to' PM-094 (infinite-population limit), pathwise: on the
    same events the HawkesN log-likelihood approaches the Hawkes one at rate 1/N."""
    assert_relation(registry, "PM-146", "reduces to", "PM-094")
    k = ExponentialKernel(1.0)
    h = Hawkes.univariate(mu=0.4, alpha=0.5, kernel=k)
    ev = h.simulate(h.initial_state(), T=200.0, rng=40).meta["events"]
    ll = h.log_likelihood(ev, 200.0)
    gaps = [abs(HawkesN(N=N, kappa=0.5, kernel=k, mu=0.4).log_likelihood(ev, 200.0) - ll)
            for N in (10**4, 10**5, 10**6)]
    assert gaps[0] > gaps[1] > gaps[2]
    assert 8 < gaps[0] / gaps[1] < 12 and 8 < gaps[1] / gaps[2] < 12


def test_hawkesn_cascade_size_tends_to_hawkes(registry):
    """Total cascade size from one initial event: Hawkes mean 1/(1-kappa); HawkesN
    agrees for large N and is smaller for a small population."""
    assert_relation(registry, "PM-146", "reduces to", "PM-094")
    kappa, R, k = 0.5, 4000, ExponentialKernel(1.0)
    big = HawkesN(N=10**6, kappa=kappa, kernel=k)
    sizes = np.array([1 + big.simulate(big.initial_state(n_initial=1), rng=g).final_state[0] for g in spawn(41, R)])
    var = kappa / (1 - kappa) ** 3  # total progeny variance, Poisson offspring
    assert abs(sizes.mean() - 1 / (1 - kappa)) < 4 * np.sqrt(var / R)
    small = HawkesN(N=4, kappa=kappa, kernel=k)
    small_sizes = np.array([1 + small.simulate(small.initial_state(n_initial=1), rng=g).final_state[0]
                            for g in spawn(42, R)])
    assert small_sizes.max() <= 4 and small_sizes.mean() < sizes.mean() - 4 * np.sqrt(var / R)


def test_hawkesn_intensity_is_sir_rate_averaged_over_recoveries(registry):
    """PM-146 'linked to' PM-003: for fixed infection times, averaging the SIR
    infection rate beta S I / N over independent Exp(gamma) recoveries gives
    the HawkesN intensity with kappa = beta / gamma, theta = gamma."""
    assert_relation(registry, "PM-146", "linked to", "PM-003")
    N, beta, gamma = 100, 1.6, 0.8
    m = HawkesN(N=N, kappa=beta / gamma, kernel=ExponentialKernel(gamma))
    times = np.array([0.0, 0.0, 0.3, 1.1, 1.4, 2.0])
    t = 2.7
    rule = m.rule()
    rule.reset(EventHistory(times, np.zeros(times.size, dtype=int), 1, t0=times[-1]))
    hawkes_n = rule.intensities(t)[0]
    rng = np.random.default_rng(43)
    R = 200_000
    alive = (times[None, :] + rng.exponential(1 / gamma, (R, times.size))) > t
    sir_rate = beta * (N - times.size) * alive.sum(axis=1) / N
    assert abs(sir_rate.mean() - hawkes_n) < 4 * sir_rate.std() / np.sqrt(R)


@pytest.mark.slow
def test_hawkesn_matches_stochastic_sir_at_large_population(registry):
    """HawkesN and SIR share their mean-field equations: at N = 2000 the
    cumulative event fraction follows the SIR ODE, and final sizes agree with
    each other (PM-003 simulated on the complete graph) and with Kermack-McKendrick."""
    assert_relation(registry, "PM-146", "linked to", "PM-003")
    N, R0, gamma, i0, R = 2000, 2.0, 1.0, 0.05, 40
    m = HawkesN(N=N, kappa=R0, kernel=ExponentialKernel(gamma))
    grid = np.linspace(0, 15, 31)
    finals, paths = [], []
    for g in spawn(44, R):
        res = m.simulate(m.initial_state(n_initial=int(i0 * N)), rng=g)
        cum = res.trajectory["cumulative"]
        pos = np.searchsorted(res.times, grid, side="right") - 1
        paths.append(np.where(pos >= 0, cum[np.maximum(pos, 0)], i0 * N) / N)
        finals.append((i0 * N + res.final_state[0]) / N)
    finals = np.array(finals)
    sol = solve_ivp(lambda t, y: [-R0 * gamma * y[0] * y[1], R0 * gamma * y[0] * y[1] - gamma * y[1]],
                    (0, 15), [1 - i0, i0], t_eval=grid, rtol=1e-11, atol=1e-13)
    assert np.abs(np.mean(paths, axis=0) - (1 - sol.y[0])).max() < 0.02
    km = m.analytic("final_size", i0=i0)
    assert abs(finals.mean() - km) < 4 * finals.std(ddof=1) / np.sqrt(R)
    # PM-003 on K_N with infection rate (R0 gamma / N) S I: the same homogeneous SIR
    sir = SIR(StaticGraph(_sp.csr_array(np.ones((N, N)) - np.eye(N)), directed=False), beta=R0 * gamma / N, gamma=gamma)
    sir_finals = np.array([sir.simulate(sir.initial_state(fraction=i0, rng=g), rng=g)["R"][-1] / N
                           for g in spawn(45, R)])
    se = np.sqrt(finals.var(ddof=1) / R + sir_finals.var(ddof=1) / R)
    assert abs(finals.mean() - sir_finals.mean()) < 4 * se


# =========================================================================== E4
def test_swing_equation_zero_inertia_limit_is_kuramoto(registry):
    """PM-117 generalizes PM-058 (zero-inertia limit): with M -> 0,
    M theta'' + D theta' = P + K sum sin(...) becomes Kuramoto with
    omega = P / D and coupling K / D. The trajectories converge at first
    order in M (error ratio -> 10 per decade; measured 9.4, 9.9)."""
    assert_relation(registry, "PM-117", "generalizes", "PM-058")
    g = StaticGraph.from_networkx(nx.connected_watts_strogatz_graph(10, 4, 0.3, seed=1))
    rng = np.random.default_rng(0)
    P, D, K = rng.normal(size=10), 0.7, 1.5
    th0 = rng.uniform(0, 2 * np.pi, 10)
    t = np.linspace(0, 10, 201)
    kur = SwingEquation(g, P=P, K=K, M=1.0, D=D).kuramoto_limit()
    np.testing.assert_allclose(kur.omega, P / D)
    assert np.isclose(kur.K, K / D) and kur.normalization == "none"
    ref = kur.simulate(th0, times=t, rtol=1e-11, atol=1e-12).states
    errs = []
    for M in (1e-2, 1e-3, 1e-4):
        sw = SwingEquation(g, P=P, K=K, M=M, D=D)
        # start on the slow manifold to leading order (velocity = Kuramoto velocity)
        res = sw.simulate(sw.initial_state(theta=th0, velocity=kur.rhs(0, th0)), times=t,
                          method="Radau", rtol=1e-11, atol=1e-12)
        errs.append(np.abs(res.states[:, :10] - ref).max())
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert ratios[0] > 9 and abs(ratios[-1] - 10) < 0.5, (errs, ratios)
    assert errs[-1] < 5e-3


# ------------------------------------------------- PM-109 / PM-105 generalize PM-045
def _voter_test_graph():
    rng = np.random.default_rng(41)
    G = nx.gnp_random_graph(15, 0.3, seed=41, directed=True)
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.3, 2.0)
    return StaticGraph.from_networkx(G)


def _same_hazards(m1, m2, sub, normalize, seed):
    """Total flip hazards of every node agree on random states."""
    r1, r2 = m1.rule(), m2.rule()
    inv = _inv_strength(sub, normalize)
    idx = np.arange(sub.n_nodes)
    for x in np.random.default_rng(seed).integers(0, 2, (25, sub.n_nodes)):
        C = neighbour_counts(sub, x, 2)
        np.testing.assert_allclose(r1.hazards(idx, x, C, inv).sum(axis=1),
                                   r2.hazards(idx, x, C, inv).sum(axis=1), rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("update", ["node", "link"])
def test_noisy_voter_without_noise_is_voter(registry, update):
    """PM-109 generalizes PM-045 (zero noise rate): identical hazards, and the
    same seeded path, since the zero-rate noise transitions never fire."""
    assert_relation(registry, "PM-109", "generalizes", "PM-045")
    g = _voter_test_graph()
    nv, v = NoisyVoter(g, noise_rate=0.0, update=update), Voter(g, update=update)
    _same_hazards(nv, v, g, update == "node", 1)
    x0 = v.initial_state(ones=[0, 3, 5, 9])
    a, b = nv.simulate(x0, rng=7, t_max=50.0), v.simulate(x0, rng=7, t_max=50.0)
    np.testing.assert_array_equal(a.final_state, b.final_state)
    np.testing.assert_allclose(a.times, b.times)


def test_qvoter_with_q1_is_voter(registry):
    """PM-105 generalizes PM-045 (q = 1, no noise): f^1 + 0 is the fraction of
    disagreeing in-neighbours, the node-update voter rate."""
    assert_relation(registry, "PM-105", "generalizes", "PM-045")
    g = _voter_test_graph()
    _same_hazards(QVoter(g, q=1, eps=0.0), Voter(g, update="node"), g, True, 2)


# ------------------------------------------------- PM-051 related to PM-114
@pytest.mark.parametrize("h", [0.0, 0.35])
def test_logit_response_on_coordination_game_is_glauber(registry, h):
    """PM-051 'related to' PM-114: with payoffs U[a, b] = J s_a s_b and
    inverse noise beta = 1/T, the logit choice is Glauber's heat bath at h = 0.
    A field h is a payoff bonus h s_a / deg spread over the in-neighbours on a
    regular graph; checked with identical hazards on random states."""
    assert_relation(registry, "PM-051", "related to", "PM-114")
    k = 4
    g = StaticGraph.from_networkx(nx.random_regular_graph(k, 12, seed=3))
    J, T = 0.8, 1.3
    s = np.array([-1.0, 1.0])
    U = J * np.outer(s, s) + (h / k) * s[:, None]
    logit, ising = LogitResponse(g, payoffs=U, beta=1 / T), IsingGlauber(g, T=T, J=J, h=h)
    _same_hazards(logit, ising, g, False, 4)


# ------------------------------------------------- PM-029 generalizes PM-027 (with the PM-027 model)
def test_rwr_zero_restart_limit_is_the_random_walk_model_stationary(registry):
    """On a strongly connected weighted digraph, RWR scores tend to
    RandomWalk's stationary law as the restart probability r -> 0 (error O(r))."""
    assert_relation(registry, "PM-029", "generalizes", "PM-027")
    rng = np.random.default_rng(71)
    while True:
        G = nx.gnp_random_graph(12, 0.3, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.2, 3.0)
    g = StaticGraph.from_networkx(G)
    pi = RandomWalk(g).analytic("stationary")
    errs = [np.abs(RandomWalkWithRestart(g, restart=r, seeds=[0]).analytic("stationary") - pi).max()
            for r in (1e-2, 1e-3, 1e-4)]
    assert errs[0] > errs[1] > errs[2]
    assert 5 < errs[0] / errs[1] < 20 and 5 < errs[1] / errs[2] < 20  # first order in r


# ------------------------------------------------- PM-031 generator of PM-027 (with the PM-027 model)
def test_laplacian_diffusion_is_poissonised_random_walk(registry):
    """With every out-strength equal to s, -L = s (P^T - I), so diffusion is
    the discrete walk run for a Poisson(s t) number of steps:
    x(t) = sum_m Pois(m; s t) (P^T)^m x0, exactly."""
    assert_relation(registry, "PM-031", "generator of", "PM-027")
    rng = np.random.default_rng(72)
    G = nx.gnp_random_graph(10, 0.4, seed=72, directed=True)
    nx.add_cycle(G, range(10))  # every node has an out-arc, so every out-strength can be s
    s = 2.5
    for u in G:
        out = list(G.successors(u))
        w = rng.uniform(0.2, 1.0, len(out))
        for v, wv in zip(out, w * s / w.sum()):
            G[u][v]["weight"] = wv
    g = StaticGraph.from_networkx(G)
    x0 = np.eye(10)[3]
    t = 1.7
    M = 80
    walk = RandomWalk(g).analytic("distribution", x0=x0, t=np.arange(M))
    pois = _stats.poisson.pmf(np.arange(M), s * t)
    np.testing.assert_allclose(LaplacianDiffusion(g).simulate(x0, times=[t]).final_state, pois @ walk,
                               rtol=1e-10, atol=1e-14)


# ------------------------------------------------- PM-110 generalizes PM-031
def test_signed_consensus_with_positive_weights_is_laplacian_consensus(registry):
    assert_relation(registry, "PM-110", "generalizes", "PM-031")
    rng = np.random.default_rng(73)
    G = nx.gnp_random_graph(9, 0.4, seed=73, directed=True)
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(0.2, 2.0)
    g = StaticGraph.from_networkx(G)
    sc, ld = SignedConsensus(g), LaplacianDiffusion(g, convention="consensus")
    np.testing.assert_allclose(sc.generator().toarray(), ld.generator().toarray(), atol=1e-15)
    x0 = rng.normal(size=9)
    t = [0.3, 1.0, 4.0]
    np.testing.assert_allclose(sc.simulate(x0, times=t).states, ld.simulate(x0, times=t).states, rtol=1e-12)


# ------------------------------------------------- PM-139 derived from PM-092
def test_inoperability_is_normalised_leontief_output_loss(registry):
    """IIM with A* = X^-1 A X and c* = X^-1 (demand loss) gives q = X^-1 (Leontief output loss)."""
    assert_relation(registry, "PM-139", "derived from", "PM-092")
    A = np.array([[0.10, 0.30, 0.00, 0.05], [0.20, 0.05, 0.25, 0.10],
                  [0.00, 0.15, 0.10, 0.30], [0.25, 0.00, 0.20, 0.05]])
    leo = Leontief.from_coefficients(A)
    d = np.array([10.0, 5.0, 8.0, 2.0])
    x_hat = leo.analytic("output", demand=d)
    loss = np.array([1.5, 0.0, 0.4, 0.0])
    iim = InoperabilityIO.from_leontief(leo, x_hat)
    q = iim.analytic("inoperability", perturbation=loss / x_hat)
    dx = x_hat - leo.analytic("output", demand=d - loss)
    np.testing.assert_allclose(q, dx / x_hat, rtol=1e-12)
