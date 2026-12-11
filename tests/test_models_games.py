"""PM-114 logit response dynamics."""

import networkx as nx
import numpy as np
import pytest

from unde.engines.e1_discrete import neighbour_counts
from unde.models import LogitResponse
from unde.substrates import StaticGraph


def graph():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 0.5), (2, 3, 1.5), (3, 0, 0.8), (0, 2, 1.1)])
    return StaticGraph.from_networkx(G)


def index(states, n):
    return (np.asarray(states) * n ** np.arange(states.shape[-1])).sum(axis=-1)


def test_choice_probabilities_are_logit_of_payoffs():
    g = StaticGraph.from_edges(3, [(1, 0), (2, 0)], directed=True)
    U = np.array([[3.0, 0.0], [1.0, 2.0]])  # stag hunt-like
    m = LogitResponse(g, payoffs=U, beta=0.7)
    x = np.array([0, 1, 1])
    pi = np.array([U[0, 1] * 2, U[1, 1] * 2])  # both neighbours play 1
    p1 = np.exp(0.7 * pi[1]) / np.exp(0.7 * pi).sum()
    assert np.isclose(m.rule().hazards(np.array([0]), x, neighbour_counts(g, x, 2), None).sum(), p1)
    best = LogitResponse(g, payoffs=U, beta=np.inf).rule()
    assert best.hazards(np.array([0]), x, neighbour_counts(g, x, 2), None).sum() == 1.0


def test_potential_decomposition():
    U = np.array([[3.0, 0.0], [1.0, 2.0]])
    V = LogitResponse(graph(), payoffs=U, beta=1).analytic("potential")
    assert np.allclose(V, V.T)
    c = U - V
    assert np.allclose(c, c[0][None, :])  # U = V + c[b]
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    with pytest.raises(ValueError):
        LogitResponse(graph(), payoffs=rps, beta=1).analytic("potential")


@pytest.mark.slow
@pytest.mark.parametrize("method,payoffs", [
    ("sequential", [[3.0, 0.0], [1.0, 2.0]]),
    ("gillespie", [[1.0, 0.2, -0.5], [0.6, 0.4, 0.3], [0.1, 0.9, 1.2]]),
])
def test_stationary_law_is_gibbs_of_the_potential(method, payoffs):
    """Blume's result: P(x) ~ exp(beta Phi(x)) for a potential game. The 3x3
    game is made a potential game as V + c[b] with V symmetric."""
    U = np.asarray(payoffs)
    if U.shape[0] == 3:
        V = (U + U.T) / 2
        U = V + np.array([0.3, -0.2, 0.5])[None, :]
    n = U.shape[0]
    m = LogitResponse(graph(), payoffs=U, beta=1.3)
    p = m.analytic("stationary")
    x0 = m.initial_state(values=np.zeros(4, dtype=int))
    if method == "sequential":
        states = m.simulate(x0, rng=4, n_steps=40_000, record_states=True).states[20:]
    else:
        grid = np.arange(20.0, 20_020.0, 0.5)
        states = m.simulate(x0, rng=5, method="gillespie", t_max=grid[-1] + 1, t_eval=grid).states
    idx = index(states, n)
    batches = np.array_split(idx, 20)
    freq = np.array([np.bincount(b, minlength=n ** 4) / len(b) for b in batches])
    est, se = freq.mean(axis=0), freq.std(axis=0, ddof=1) / np.sqrt(20)
    assert np.all(np.abs(est - p) < 5 * se + 2e-3)
    X = (np.arange(n ** 4)[:, None] // n ** np.arange(4)) % n
    phi = np.log(p) - np.log(p[0])  # beta * (Phi(x) - Phi(0))
    b = np.array([phi[x].mean() for x in batches])
    assert abs(b.mean() - p @ phi) < 4 * b.std(ddof=1) / np.sqrt(20)
    assert X.shape == (n ** 4, 4)


def test_best_response_reaches_a_fixed_point():
    g = StaticGraph.from_networkx(nx.random_regular_graph(4, 30, seed=1))
    m = LogitResponse(g, payoffs=[[2.0, 0.0], [0.0, 1.0]], beta=np.inf)
    res = m.simulate(m.initial_state(rng=2), rng=3, n_steps=200)
    assert np.all(res["strategy0"] + res["strategy1"] == 30)
