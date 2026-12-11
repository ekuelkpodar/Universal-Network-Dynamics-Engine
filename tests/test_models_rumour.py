"""PM-008 Maki-Thompson rumour model."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from unde.core import spawn
from unde.models import MakiThompson
from unde.substrates import StaticGraph


def complete(N):
    return StaticGraph(sparse.csr_array(np.ones((N, N)) - np.eye(N)), directed=False)


def test_classical_limit_is_sudbury_constant():
    """lam = alpha, one spreader in a large population: x_inf solves x = exp(-2(1 - x)), 0.2032."""
    m = MakiThompson(complete(10), lam=1.0, alpha=1.0)
    x = m.analytic("final_ignorant_fraction", y0=1e-12)
    assert np.isclose(x, np.exp(-2 * (1 - x)), atol=1e-12) and abs(x - 0.2032) < 1e-4
    for rho, y0 in ((2.0, 0.05), (0.5, 0.2)):
        m = MakiThompson(complete(10), lam=rho, alpha=1.0)
        x, x0 = m.analytic("final_ignorant_fraction", y0=y0), 1 - y0
        assert np.isclose(np.log(x / x0), -rho * (1 - x) - (x0 - x), atol=1e-12)
        assert x < 1 / (1 + rho)  # the non-trivial root


@pytest.mark.slow
@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_complete_graph_final_size_matches_mean_field(lam):
    """K_1000, one spreader: mean final ignorant fraction matches x_inf
    (fluctuations O(N^-1/2) per run, bias O(1/N))."""
    N, R = 1000, 40
    m = MakiThompson(complete(N), lam=lam, alpha=1.0)
    x0 = m.initial_state(spreaders=[0])
    finals = []
    for g in spawn(31, R):
        res = m.simulate(x0, rng=g)
        assert res.meta["stop_reason"] == "absorbing" and res["Y"][-1] == 0
        finals.append(res["X"][-1] / N)
    finals = np.array(finals)
    expect = m.analytic("final_ignorant_fraction", y0=1 / N)
    assert abs(finals.mean() - expect) < 4 * finals.std(ddof=1) / np.sqrt(R) + 2 / N


def test_only_the_initiating_spreader_stifles():
    """Two adjacent spreaders, nobody else: each stifles at rate alpha; they
    never stifle together, so the first event leaves one spreader."""
    g = StaticGraph.from_edges(2, [(0, 1)], directed=False)
    m = MakiThompson(g, lam=1.0, alpha=0.8)
    for gen in spawn(5, 50):
        res = m.simulate(np.array([1, 1]), rng=gen)
        np.testing.assert_array_equal(res["Y"], [2, 1, 0])
    # The second spreader stifles on contact with the stifler, at the same rate.
    waits = np.array([np.diff(m.simulate(np.array([1, 1]), rng=gen).times) for gen in spawn(6, 4000)])
    assert abs(waits[:, 0].mean() - 1 / 1.6) < 4 * (1 / 1.6) / np.sqrt(4000)
    assert abs(waits[:, 1].mean() - 1 / 0.8) < 4 * (1 / 0.8) / np.sqrt(4000)


def test_needs_undirected_graph():
    with pytest.raises(ValueError):
        MakiThompson(StaticGraph.from_edges(2, [(0, 1)], directed=True), lam=1, alpha=1)
    g = StaticGraph.from_networkx(nx.path_graph(5))
    res = MakiThompson(g, lam=1.0, alpha=1.0).simulate(np.array([1, 0, 0, 0, 0]), rng=2)
    assert np.all(res["X"] + res["Y"] + res["Z"] == 5)
