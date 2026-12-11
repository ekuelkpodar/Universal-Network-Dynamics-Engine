"""Engine-level tests with toy rules, independent of any model."""

import networkx as nx
import numpy as np
import pytest
from scipy import linalg, sparse, stats

from unde.engines import e1_discrete as E1
from unde.engines import e2_monotone as E2
from unde.engines import e3_linear as E3
from unde.substrates import StaticGraph


def empty_graph(n):
    return StaticGraph(sparse.csr_array((n, n)), directed=False)


# =========================================================================== E1
DECAY = E1.TransitionRule(2, (E1.Spontaneous(1, 0, 0.7),))


def test_gillespie_pure_decay_matches_exponential():
    n, mu, t = 20_000, 0.7, 1.3
    run = E1.gillespie(empty_graph(n), DECAY, np.ones(n, dtype=int), rng=1, t_max=5.0)
    frac = E1.sample_counts(run.times, run.counts, np.array([t]))[0, 1] / n
    p = np.exp(-mu * t)
    assert abs(frac - p) < 4 * np.sqrt(p * (1 - p) / n)
    assert run.stop_reason == "t_max"


def test_gillespie_absorbs_when_no_rate():
    n = 50
    run = E1.gillespie(empty_graph(n), DECAY, np.ones(n, dtype=int), rng=2)
    assert run.stop_reason == "absorbing" and run.n_events == n
    assert run.final_state.sum() == 0
    assert np.all(run.counts.sum(axis=1) == n)
    assert np.all(np.diff(run.times) > 0)


def test_gillespie_induced_waiting_time_and_competition():
    # 0 -> 1 with weight w; node 0 in state 1 induces node 1 (state 0 -> 1) at beta*w,
    # while node 1 can also go 0 -> 2 spontaneously at gamma.
    beta, w, gamma = 2.0, 1.5, 1.0
    sub = StaticGraph(np.array([[0, w], [0, 0]]), directed=True)
    rule = E1.TransitionRule(3, (E1.Induced(0, 1, 1, beta), E1.Spontaneous(0, 2, gamma)))
    rng = np.random.default_rng(3)
    waits, induced = [], 0
    R = 4000
    for _ in range(R):
        run = E1.gillespie(sub, rule, np.array([1, 0]), rng=rng)
        waits.append(run.times[-1])
        induced += run.final_state[1] == 1
    # waiting time ~ Exp(beta*w + gamma)
    assert stats.kstest(waits, "expon", args=(0, 1 / (beta * w + gamma))).pvalue > 1e-3
    p = beta * w / (beta * w + gamma)
    assert abs(induced / R - p) < 4 * np.sqrt(p * (1 - p) / R)


def test_gillespie_direction_follows_arcs():
    # 0 -> 1 only: node 1 in state 1 cannot induce node 0.
    sub = StaticGraph(np.array([[0, 1.0], [0, 0]]), directed=True)
    rule = E1.TransitionRule(2, (E1.Induced(0, 1, 1, 5.0),))
    run = E1.gillespie(sub, rule, np.array([0, 1]), rng=0)
    assert run.stop_reason == "absorbing" and run.n_events == 0


def test_gillespie_normalized_rates():
    # node 2 has in-neighbours 0 (state 1) and 1 (state 0): normalized rate = beta/2
    sub = StaticGraph(np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, 0]]), directed=True)
    rule = E1.TransitionRule(2, (E1.Induced(0, 1, 1, 2.0),), normalize=True)
    rng = np.random.default_rng(4)
    waits = [E1.gillespie(sub, rule, np.array([1, 0, 0]), rng=rng).times[-1] for _ in range(3000)]
    assert stats.kstest(waits, "expon", args=(0, 1.0)).pvalue > 1e-3


def test_gillespie_reproducible_and_t_eval():
    g = StaticGraph.from_networkx(nx.erdos_renyi_graph(200, 0.05, seed=1))
    rule = E1.TransitionRule(2, (E1.Induced(0, 1, 1, 0.3), E1.Spontaneous(1, 0, 1.0)))
    x0 = np.zeros(200, dtype=int)
    x0[:20] = 1
    grid = np.linspace(0, 4, 9)
    a = E1.gillespie(g, rule, x0, rng=11, t_max=4, t_eval=grid)
    b = E1.gillespie(g, rule, x0, rng=11, t_max=4, t_eval=grid)
    c = E1.gillespie(g, rule, x0, rng=12, t_max=4)
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_array_equal(a.states, b.states)
    assert len(a.times) != len(c.times) or not np.array_equal(a.times, c.times)
    # snapshots agree with the recorded counts
    np.testing.assert_array_equal(a.states.sum(axis=1), E1.sample_counts(a.times, a.counts, grid)[:, 1])
    np.testing.assert_array_equal(x0, a.states[0])


def test_gillespie_rejects_bad_state():
    with pytest.raises(ValueError):
        E1.gillespie(empty_graph(3), DECAY, np.array([0, 1, 2]), rng=0)
    with pytest.raises(TypeError, match="rng is required"):
        E1.gillespie(empty_graph(3), DECAY, np.array([0, 1, 1]), rng=None)


def test_rule_validation():
    with pytest.raises(ValueError):
        E1.TransitionRule(2, (E1.Spontaneous(0, 2, 1.0),))
    with pytest.raises(ValueError):
        E1.TransitionRule(2, (E1.Spontaneous(0, 1, -1.0),))
    with pytest.raises(ValueError):
        E1.TransitionRule(2, (E1.Spontaneous(1, 1, 1.0),))


def test_stepped_decay_is_exact_geometric():
    # Exponential discretisation of a spontaneous transition is exact: survival = exp(-mu * k * dt)
    n, mu, dt, steps = 20_000, 0.7, 0.1, 13
    run = E1.synchronous(empty_graph(n), DECAY.discretize(dt), np.ones(n, dtype=int), rng=5, n_steps=steps)
    p = np.exp(-mu * steps * dt)
    assert abs(run.counts[-1, 1] / n - p) < 4 * np.sqrt(p * (1 - p) / n)
    np.testing.assert_allclose(run.times[-1], steps * dt)


SI_FAST = E1.TransitionRule(2, (E1.Induced(0, 1, 1, 1e9),)).discretize(1.0)  # infection w.p. 1


def test_synchronous_vs_asynchronous_semantics():
    n = 30
    path = StaticGraph.from_networkx(nx.path_graph(n))
    x0 = np.zeros(n, dtype=int)
    x0[0] = 1
    for seed in range(5):
        run = E1.synchronous(path, SI_FAST, x0, rng=seed, n_steps=3, record_states=True)
        assert list(run.counts[:, 1]) == [1, 2, 3, 4]  # one hop per synchronous step
    sizes = [E1.asynchronous(path, SI_FAST, x0, rng=s, n_steps=1).counts[-1, 1] for s in range(20)]
    assert min(sizes) >= 2 and max(sizes) > 2  # in-place updates can chain within a sweep


class Majority:
    """Toy deterministic rule: adopt the state held by the strict majority of in-neighbours."""
    n_states = 2

    def update(self, idx, x, C, rng):
        c = C[idx]
        out = x[idx].copy()
        out[c[:, 1] > c[:, 0]] = 1
        out[c[:, 0] > c[:, 1]] = 0
        return out


def test_generic_node_update_rule_and_fixed_point():
    # Bipartite blinker: star centre 0 and leaves; synchronous majority oscillates on K2.
    k2 = StaticGraph.from_networkx(nx.path_graph(2))
    run = E1.synchronous(k2, Majority(), np.array([0, 1]), rng=0, n_steps=4)
    assert [tuple(s) for s in [run.final_state]] == [(0, 1)]  # period-2 oscillation
    ring = StaticGraph.from_networkx(nx.cycle_graph(10))
    x0 = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1])
    run = E1.synchronous(ring, Majority(), x0, rng=0, n_steps=100, until_fixed_point=True)
    assert run.stop_reason == "fixed_point" and run.final_state.sum() == 10


def test_stepped_requires_discretized_rule():
    with pytest.raises(TypeError, match="discretize"):
        E1.synchronous(empty_graph(2), DECAY, np.array([1, 1]), rng=0, n_steps=1)


# =========================================================================== E2
class Always:
    def __init__(self, ok): self.ok = ok
    def trial(self, src, dst, arc, rng): return np.full(len(src), self.ok)


class SumThreshold:
    def __init__(self, sub, theta):
        self.w = sub.adjacency().data
        self.thresholds = np.asarray(theta, dtype=float)
    def increment(self, src, dst, arc): return self.w[arc]


def test_out_arcs_matches_csr():
    g = StaticGraph.from_networkx(nx.gnp_random_graph(30, 0.2, seed=3, directed=True))
    F = np.array([0, 5, 7, 29])
    src, dst, arc = E2.out_arcs(g, F)
    A = g.adjacency()
    expected = {(int(u), int(v)) for u in F for v in A.indices[A.indptr[u]:A.indptr[u + 1]]}
    assert set(zip(src.tolist(), dst.tolist())) == expected
    np.testing.assert_array_equal(A.indices[arc], dst)


def test_expand_trial_all_succeed_gives_bfs():
    G = nx.gnp_random_graph(80, 0.04, seed=7, directed=True)
    g = StaticGraph.from_networkx(G)
    run = E2.expand(g, [0, 1], Always(True))
    reach = {0, 1} | nx.descendants(G, 0) | nx.descendants(G, 1)
    assert set(np.flatnonzero(run.active)) == reach
    dist = nx.multi_source_dijkstra_path_length(G, {0, 1}, weight=lambda u, v, d: 1)
    for v, d in dist.items():
        assert run.activation_step[v] == d
    assert run.new_per_step.sum() == len(reach)


def test_expand_trial_none_succeed_gives_seeds():
    g = StaticGraph.from_networkx(nx.complete_graph(10))
    run = E2.expand(g, [3], Always(False))
    assert np.flatnonzero(run.active).tolist() == [3] and run.n_steps == 0


def test_expand_threshold_and_max_steps():
    g = StaticGraph.from_networkx(nx.path_graph(6))
    run = E2.expand(g, [0], SumThreshold(g, np.full(6, 1.0)))
    assert run.active.all() and run.activation_step.tolist() == [0, 1, 2, 3, 4, 5]
    run = E2.expand(g, [0], SumThreshold(g, np.full(6, 1.0)), max_steps=2)
    assert run.active.sum() == 3 and run.stop_reason == "max_steps"
    # threshold 2 on a path interior: needs both neighbours
    run = E2.expand(g, [0, 2], SumThreshold(g, np.full(6, 2.0)))
    assert np.flatnonzero(run.active).tolist() == [0, 1, 2]


def test_expand_threshold_tolerance():
    # three increments of 1/3 must meet a threshold of exactly 1
    g = StaticGraph(np.array([[0, 0, 0, 1 / 3], [0, 0, 0, 1 / 3], [0, 0, 0, 1 / 3], [0, 0, 0, 0]]), directed=True)
    run = E2.expand(g, [0, 1, 2], SumThreshold(g, np.array([1, 1, 1, 1.0])))
    assert run.active[3]


# =========================================================================== E3
def _random_substochastic(n, seed, scale=0.9):
    rng = np.random.default_rng(seed)
    M = rng.random((n, n)) * (rng.random((n, n)) < 0.3)
    M /= np.maximum(M.sum(axis=1, keepdims=True), 1e-12)
    return scale * M


def test_iterate_matches_solve():
    M = _random_substochastic(40, 1)
    b = np.random.default_rng(2).random(40)
    it = E3.iterate(M, np.zeros(40), b=b, tol=1e-14)
    x = E3.solve(M, b)
    assert it.converged
    np.testing.assert_allclose(it.x, x, rtol=1e-10)
    np.testing.assert_allclose(x, np.linalg.solve(np.eye(40) - M, b), rtol=1e-10)


def test_iterate_fixed_steps_and_record():
    M = np.array([[0, 1.0], [1.0, 0]])
    it = E3.iterate(M, [1.0, 0.0], n_iter=3, record=True)
    assert it.n_iter == 3 and not it.converged
    np.testing.assert_array_equal(it.trajectory, [[1, 0], [0, 1], [1, 0], [0, 1]])


def test_propagate_matches_dense_expm():
    rng = np.random.default_rng(3)
    G = rng.normal(size=(15, 15)) * (rng.random((15, 15)) < 0.3)
    x0 = rng.random(15)
    times = np.array([0.7, 0.0, 2.0, 0.3])
    out = E3.propagate(sparse.csr_array(G), x0, times)
    for t, row in zip(times, out):
        np.testing.assert_allclose(row, linalg.expm(t * G) @ x0, rtol=1e-9, atol=1e-12)


def test_stationary_distribution_and_spectral_radius():
    P = _random_substochastic(25, 4, scale=1.0)
    P[P.sum(axis=1) == 0, 0] = 1.0
    P = P + 0.01
    P /= P.sum(axis=1, keepdims=True)
    pi = E3.stationary_distribution(P)
    w, V = np.linalg.eig(P.T)
    v = np.real(V[:, np.argmin(abs(w - 1))])
    np.testing.assert_allclose(pi, v / v.sum(), atol=1e-12)
    assert abs(E3.spectral_radius(P) - 1.0) < 1e-10
    with pytest.raises(ValueError):
        E3.stationary_distribution(P * 0.5)
    # two closed classes -> not unique
    with pytest.raises(np.linalg.LinAlgError):
        E3.stationary_distribution(np.eye(3))


def test_stepped_dt_must_agree_with_rule():
    with pytest.raises(ValueError, match="disagrees"):
        E1.synchronous(empty_graph(2), DECAY.discretize(0.1), np.array([1, 1]), rng=0, n_steps=1, dt=1.0)


def test_stationary_distribution_detects_two_closed_classes():
    # two disjoint 2-cycles with laziness: rank-deficient by 2, spsolve alone would not notice
    P = np.array([[0.5, 0.5, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0.5, 0.5]])
    assert E3.closed_class_count(P) == 2
    with pytest.raises(np.linalg.LinAlgError, match="2 closed classes"):
        E3.stationary_distribution(P)
    # a transient state feeding one closed class is fine
    Q = np.array([[0.2, 0.8, 0], [0, 0.5, 0.5], [0, 0.5, 0.5]])
    np.testing.assert_allclose(E3.stationary_distribution(Q), [0, 0.5, 0.5], atol=1e-12)


def _awkward_weights_digraph(seed=0, n=12):
    """Strongly connected digraph with weights like 0.1, 0.7, 0.3 whose
    sums are not exact in floating point."""
    rng = np.random.default_rng(seed)
    while True:
        G = nx.gnp_random_graph(n, 0.35, seed=int(rng.integers(1 << 30)), directed=True)
        if nx.is_strongly_connected(G):
            break
    for u, v in G.edges:
        G[u][v]["weight"] = float(rng.choice([0.1, 0.2, 0.3, 0.7, 1.1]))
    return StaticGraph.from_networkx(G)


def test_gillespie_weighted_counts_reach_exact_zero():
    """Regression: incremental updates of weighted neighbour sums left
    rounding residues (~1e-16) where the true sum was 0, giving spurious
    events at t ~ 1e18 instead of absorption. Two-opinion copying rule
    (voter-like) and SIR-like rule on awkward weights must absorb promptly."""
    g = _awkward_weights_digraph()
    copy = E1.TransitionRule(2, (E1.Induced(0, 1, 1, 1.0), E1.Induced(1, 0, 0, 1.0)), normalize=True)
    sir = E1.TransitionRule(3, (E1.Induced(0, 1, 1, 0.8), E1.Spontaneous(1, 2, 1.0)))
    for s in range(30):
        x0 = np.random.default_rng(s).integers(0, 2, g.n_nodes)
        run = E1.gillespie(g, copy, x0, rng=s, max_events=100_000)
        assert run.stop_reason == "absorbing" and run.times[-1] < 1e4
        assert run.final_state.min() == run.final_state.max()
        run = E1.gillespie(g, sir, x0, rng=s)
        assert run.stop_reason == "absorbing" and run.times[-1] < 1e4
        assert (run.final_state != 1).all()


def test_async_weighted_counts_reach_exact_zero():
    g = _awkward_weights_digraph(1)
    copy = E1.TransitionRule(2, (E1.Induced(0, 1, 1, 1.0), E1.Induced(1, 0, 0, 1.0)), normalize=True)
    x0 = np.random.default_rng(0).integers(0, 2, g.n_nodes)
    run = E1.asynchronous(g, copy.discretize(0.5), x0, rng=0, n_steps=5000)
    final = run.final_state
    assert final.min() == final.max()
    C = E1.neighbour_counts(g, final, 2)
    other = 1 - final[0]
    assert np.all(C[:, other] == 0.0)


# ------------------------------------------------- E1 count-dependent transitions
def test_gillespie_dependent_rate_waiting_time():
    """Node 3 has three in-neighbours in state 1; rate c1^2 = 9 means Exp(9) waiting."""
    sub = StaticGraph.from_edges(4, [(0, 3), (1, 3), (2, 3)], directed=True)
    rule = E1.TransitionRule(2, (E1.Dependent(0, 1, lambda c: c[:, 1] ** 2),))
    waits = [E1.gillespie(sub, rule, np.array([1, 1, 1, 0]), rng=g).times[-1]
             for g in np.random.default_rng(4).spawn(3000)]
    assert stats.kstest(waits, "expon", args=(0, 1 / 9)).pvalue > 1e-3


def test_dependent_rate_sees_normalized_counts_and_validates():
    sub = StaticGraph(np.array([[0, 2.0], [0, 0]]), directed=True)
    seen = []
    rule = E1.TransitionRule(2, (E1.Dependent(0, 1, lambda c: seen.append(c.copy()) or np.ones(len(c))),),
                             normalize=True)
    E1.gillespie(sub, rule, np.array([1, 0]), rng=1)
    np.testing.assert_allclose(seen[0], [[0.0, 1.0]])  # only node 1 is in state 0; it sees weight 2 / strength 2
    bad = E1.TransitionRule(2, (E1.Dependent(0, 1, lambda c: -np.ones(len(c))),))
    with pytest.raises(ValueError):
        E1.gillespie(sub, bad, np.array([1, 0]), rng=1)
    with pytest.raises(ValueError):
        E1.TransitionRule(2, (E1.Dependent(0, 1, 3.0),))


def test_sequential_rule_flip_probability_is_the_rate():
    """One update per sweep with probability p: first flip is Geometric(p)."""
    n, p = 4000, 0.3
    rule = E1.TransitionRule(2, (E1.Spontaneous(1, 0, p),)).sequential()
    run = E1.asynchronous(empty_graph(n), rule, np.ones(n, dtype=int), rng=5, n_steps=3)
    for k in range(1, 4):
        q = (1 - p) ** k
        assert abs(run.counts[k, 1] / n - q) < 4 * np.sqrt(q * (1 - q) / n)
    with pytest.raises(ValueError):
        too_big = E1.TransitionRule(2, (E1.Spontaneous(1, 0, 0.7), E1.Spontaneous(1, 0, 0.6))).sequential()
        E1.asynchronous(empty_graph(3), too_big, np.ones(3, dtype=int), rng=1, n_steps=1)


def test_birth_death_stationary_solves_the_generator():
    rng = np.random.default_rng(6)
    K = 9
    up, down = rng.uniform(0.1, 3, K), rng.uniform(0.1, 3, K)
    pi = E1.birth_death_stationary(up, down)
    Q = np.zeros((K + 1, K + 1))
    Q[np.arange(K), np.arange(1, K + 1)] = up
    Q[np.arange(1, K + 1), np.arange(K)] = down
    Q -= np.diag(Q.sum(axis=1))
    np.testing.assert_allclose(pi @ Q, 0, atol=1e-14)
    assert np.isclose(pi.sum(), 1)
    with pytest.raises(ValueError):
        E1.birth_death_stationary([1.0, 0.0], [1.0, 1.0])


def test_time_average_counts():
    times = np.array([0.0, 1.0, 3.0])
    counts = np.array([2, 0, 1])
    np.testing.assert_allclose(E1.time_average_counts(times, counts, 0.5, 4.0, 3), [2 / 3.5, 1 / 3.5, 0.5 / 3.5])
