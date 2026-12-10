"""PM-002 SIS and PM-003 SIR."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from unde.core import Capability, spawn
from unde.engines.e1_discrete import sample_counts
from unde.models import SIR, SIS
from unde.substrates import StaticGraph


def complete(N):
    return StaticGraph(sparse.csr_array(np.ones((N, N)) - np.eye(N)), directed=False)


def mean_prevalence(model, N, compartment, grid, i0, R, seed, **run):
    traj = []
    for g in spawn(seed, R):
        res = model.simulate(model.initial_state(fraction=i0, rng=g), rng=g, **run)
        traj.append(sample_counts(res.times, res[compartment], grid) / N)
    return np.mean(traj, axis=0)


# =========================================================================== SIS
BT, MU = 2.0, 1.0  # beta*(N-1) and recovery rate: mean-field i* = 1 - MU/BT = 0.5


def ode(f, y0, grid):
    sol = solve_ivp(f, (grid[0], grid[-1]), y0, t_eval=grid, method="DOP853", rtol=1e-11, atol=1e-13)
    assert sol.success
    return sol.y.T


def sis_ode(grid, i0):
    return ode(lambda t, y: [BT * y[0] * (1 - y[0]) - MU * y[0]], [i0], grid)[:, 0]


@pytest.mark.slow
def test_sis_complete_graph_converges_to_mean_field_ode():
    """Mean prevalence on K_N approaches the mean-field ODE
    di/dt = beta (N-1) i (1-i) - mu i as N grows (error ~ N^-1/2)."""
    grid = np.linspace(0, 8, 33)
    ode = sis_ode(grid, 0.1)
    errs = {}
    for N in (100, 1600):
        m = SIS(complete(N), beta=BT / (N - 1), mu=MU)
        errs[N] = np.abs(mean_prevalence(m, N, "I", grid, 0.1, 20, N, t_max=8.0) - ode).max()
    assert errs[1600] < errs[100] / 2
    assert errs[1600] < 0.02


def test_sis_analytic_mean_field_matches_ode():
    N = 50
    m = SIS(complete(N), beta=BT / (N - 1), mu=MU)
    grid = np.linspace(0, 8, 33)
    np.testing.assert_allclose(m.analytic("mean_field", t=grid, i0=0.1), sis_ode(grid, 0.1), atol=1e-9)
    assert m.analytic("endemic_prevalence") == pytest.approx(0.5)
    sub = SIS(complete(N), beta=0.5 / (N - 1), mu=MU)
    assert sub.analytic("endemic_prevalence") == 0.0


def test_sis_nimfa_threshold_is_inverse_spectral_radius():
    G = nx.barabasi_albert_graph(300, 3, seed=1)
    m = SIS(StaticGraph.from_networkx(G), beta=0.1, mu=1.0)
    lam = np.max(np.abs(np.linalg.eigvalsh(nx.to_numpy_array(G))))
    assert m.analytic("epidemic_threshold") == pytest.approx(1 / lam, rel=1e-10)
    assert SIS(complete(40), beta=1, mu=1).analytic("epidemic_threshold") == pytest.approx(1 / 39)


def test_sis_needs_a_stopping_rule():
    m = SIS(complete(10), beta=0.1, mu=1)
    with pytest.raises(ValueError, match="t_max"):
        m.simulate(m.initial_state(infected=[0]), rng=0)


# =========================================================================== SIR
B_R0, GAMMA = 2.0, 1.0


def sir_ode(grid, i0):
    return ode(lambda t, y: [-B_R0 * y[0] * y[1], B_R0 * y[0] * y[1] - GAMMA * y[1]], [1 - i0, i0], grid)


@pytest.mark.slow
def test_sir_complete_graph_converges_to_mean_field_ode():
    grid = np.linspace(0, 15, 31)
    ode_i = sir_ode(grid, 0.05)[:, 1]
    errs = {}
    for N in (100, 1600):
        m = SIR(complete(N), beta=B_R0 / (N - 1), gamma=GAMMA)
        errs[N] = np.abs(mean_prevalence(m, N, "I", grid, 0.05, 20, N) - ode_i).max()
    assert errs[1600] < errs[100] / 2
    assert errs[1600] < 0.02


@pytest.mark.slow
def test_sir_final_size_matches_final_size_equation():
    """Mean attack rate on K_2000 vs s_inf = s0 exp(-R0 (1 - s_inf)), within 4 SE."""
    N, R, i0 = 2000, 40, 0.05
    m = SIR(complete(N), beta=B_R0 / (N - 1), gamma=GAMMA)
    finals = []
    for g in spawn(99, R):
        res = m.simulate(m.initial_state(fraction=i0, rng=g), rng=g)
        assert res.meta["stop_reason"] == "absorbing"
        assert res["I"][-1] == 0
        finals.append(res["R"][-1] / N)
    finals = np.array(finals)
    # independent numerical solution of the final-size equation
    s0 = 1 - i0
    s_inf = brentq(lambda s: s - s0 * np.exp(-B_R0 * (1 - s)), 1e-9, 1 / B_R0, xtol=1e-15)
    assert m.analytic("final_size", i0=i0) == pytest.approx(1 - s_inf, abs=1e-12)
    assert m.analytic("R0") == pytest.approx(B_R0)
    se = finals.std(ddof=1) / np.sqrt(R)
    assert abs(finals.mean() - (1 - s_inf)) < 4 * se


def test_sir_seed_escapes_with_exact_probability():
    """Seed at the centre of a star with k leaves: the probability it recovers
    before infecting anyone is gamma / (gamma + k beta) (competing exponentials)."""
    k, beta, gamma, R = 5, 0.3, 1.0, 5000
    m = SIR(StaticGraph.from_networkx(nx.star_graph(k)), beta=beta, gamma=gamma)
    x0 = m.initial_state(infected=[0])
    escapes = np.mean([m.simulate(x0, rng=g)["R"][-1] == 1 for g in spawn(3, R)])
    p = gamma / (gamma + k * beta)
    assert abs(escapes - p) < 4 * np.sqrt(p * (1 - p) / R)


def test_sir_conservation_and_monotonicity():
    G = nx.erdos_renyi_graph(300, 0.03, seed=2)
    m = SIR(StaticGraph.from_networkx(G), beta=0.5, gamma=1.0)
    res = m.simulate(m.initial_state(count=5, rng=1), rng=2)
    total = res["S"] + res["I"] + res["R"]
    assert np.all(total == 300)
    assert np.all(np.diff(res["S"]) <= 0) and np.all(np.diff(res["R"]) >= 0)
    np.testing.assert_array_equal(np.bincount(res.final_state, minlength=3), [res["S"][-1], 0, res["R"][-1]])


def test_sir_t_eval_snapshots():
    m = SIR(complete(60), beta=0.05, gamma=1.0)
    grid = np.linspace(0, 2, 5)
    res = m.simulate(m.initial_state(infected=[0, 1, 2]), rng=4, t_max=2.0, t_eval=grid)
    assert res.states.shape == (5, 60)
    np.testing.assert_array_equal((res.states == 1).sum(axis=1), sample_counts(res.times, res["I"], grid))


def test_epidemic_validation_and_reproducibility():
    g = complete(30)
    with pytest.raises(ValueError):
        SIR(g, beta=-1, gamma=1)
    with pytest.raises(ValueError, match="non-negative"):
        SIS(StaticGraph(np.array([[0, -1.0], [-1.0, 0]]), directed=False), beta=1, mu=1)
    m = SIR(g, beta=0.1, gamma=1)
    x0 = m.initial_state(count=3, rng=7)
    np.testing.assert_array_equal(x0, m.initial_state(count=3, rng=7))
    a, b = m.simulate(x0, rng=8), m.simulate(x0, rng=8)
    np.testing.assert_array_equal(a.times, b.times)
    with pytest.raises(TypeError, match="rng"):
        m.simulate(x0, rng=None)
    assert SIR.supports(Capability.ANALYTIC) and not SIR.supports(Capability.INTERVENE)


def test_model_records_come_from_workbook(registry):
    assert SIS.record is registry.get("PM-002") and SIR.record.key_parameters == "β, γ"
    assert SIR.record.engine == SIR.engine == "E1"


# =========================================================================== stepped schemes
@pytest.mark.parametrize("method", ["synchronous", "asynchronous"])
def test_stepped_infection_time_is_exactly_geometric(method):
    """Two nodes, 0 infected (no recovery), 1 susceptible: in each step 1 is
    infected with probability 1 - exp(-beta dt), whatever the update order."""
    beta, dt, R = 0.8, 0.25, 3000
    m = SIR(StaticGraph.from_networkx(nx.path_graph(2)), beta=beta, gamma=0.0)
    x0 = m.initial_state(infected=[0])
    steps = []
    for g in spawn(10, R):
        res = m.simulate(x0, rng=g, method=method, dt=dt, n_steps=80)  # P(not infected) ~ 1e-7
        assert res["I"][-1] == 2
        steps.append(int(np.argmax(res["I"] == 2)))
    q = 1 - np.exp(-beta * dt)
    assert abs(np.mean(steps) - 1 / q) < 4 * np.sqrt((1 - q) / q**2 / R)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["synchronous", "asynchronous"])
def test_stepped_sir_final_size_converges_to_gillespie(method):
    """The exponential discretisation is consistent: at small dt the mean
    final size on K_50 agrees with exact Gillespie runs within 4 SE."""
    N, R = 50, 100
    m = SIR(complete(N), beta=B_R0 / (N - 1), gamma=GAMMA)
    exact = [m.simulate(m.initial_state(count=5, rng=g), rng=g)["R"][-1] / N for g in spawn(20, 400)]
    stepped = [m.simulate(m.initial_state(count=5, rng=g), rng=g, method=method, dt=0.05, n_steps=300)["R"][-1] / N
               for g in spawn(21, R)]
    se = np.sqrt(np.var(exact, ddof=1) / len(exact) + np.var(stepped, ddof=1) / R)
    assert abs(np.mean(stepped) - np.mean(exact)) < 4 * se
