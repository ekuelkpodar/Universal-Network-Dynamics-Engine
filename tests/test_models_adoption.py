"""PM-024 Bass diffusion and PM-026 Gompertz on E4."""

import numpy as np
import pytest
from scipy import sparse

from unde.engines import e1_discrete as E1
from unde.models import Bass, Gompertz
from unde.substrates import StaticGraph

T = np.linspace(0, 30, 301)


# =========================================================================== Bass
@pytest.mark.parametrize("p,q,N0", [(0.03, 0.38, 0.0), (0.01, 0.5, 0.0), (0.2, 0.1, 0.0),
                                    (0.03, 0.38, 0.4), (0.0, 0.6, 0.02), (0.05, 0.0, 0.1)])
def test_bass_matches_closed_form(p, q, N0):
    m = 1000.0
    model = Bass(p=p, q=q, m=m)
    res = model.simulate(model.initial_state(adopters=N0 * m), times=T)
    exact = model.analytic("cumulative", times=T, adopters0=N0 * m)
    np.testing.assert_allclose(res["adopters"], exact, rtol=1e-8, atol=1e-8 * m)
    assert np.all(np.diff(res["adopters"]) >= 0) and res["adopters"][-1] <= m


def test_bass_original_closed_form_from_zero():
    """Bass (1969) eq.: F = (1 - e^{-(p+q)t}) / (1 + (q/p) e^{-(p+q)t})."""
    p, q = 0.03, 0.38
    e = np.exp(-(p + q) * T)
    F = (1 - e) / (1 + q / p * e)
    np.testing.assert_allclose(Bass(p=p, q=q).analytic("cumulative", times=T), F, rtol=1e-13, atol=1e-15)


def test_bass_limits_logistic_and_exponential():
    q, F0 = 0.6, 0.02
    logistic = 1 / (1 + (1 - F0) / F0 * np.exp(-q * T))
    np.testing.assert_allclose(Bass(p=0.0, q=q).analytic("cumulative", times=T, adopters0=F0), logistic,
                               rtol=1e-12)
    # p -> 0 approaches the logistic curve at first order in p.
    gaps = np.array([np.abs(Bass(p=p, q=q).analytic("cumulative", times=T, adopters0=F0) - logistic).max()
                     for p in (1e-3, 1e-4, 1e-5)])
    np.testing.assert_allclose(gaps[:-1] / gaps[1:], 10, rtol=0.05)
    p = 0.05
    np.testing.assert_allclose(Bass(p=p, q=0.0).analytic("cumulative", times=T), 1 - np.exp(-p * T),
                               rtol=1e-12, atol=1e-15)


def test_bass_peak_time_and_rate():
    p, q, m = 0.03, 0.38, 500.0
    model = Bass(p=p, q=q, m=m)
    t_star = model.analytic("peak_time")
    assert np.isclose(t_star, np.log(q / p) / (p + q), rtol=1e-12)
    fine = np.linspace(0, 20, 200_001)
    res = model.simulate(model.initial_state(), times=fine)
    k = np.argmax(res["adoption_rate"])
    assert abs(fine[k] - t_star) < 2e-4
    assert np.isclose(res["adoption_rate"][k], model.analytic("peak_rate"), rtol=1e-8)
    assert np.isclose(model.analytic("peak_rate"), m * (p + q) ** 2 / (4 * q))
    # From a later start the peak time shifts back by exactly that much.
    N1 = model.analytic("cumulative", times=np.array([2.0]))[0]
    assert np.isclose(model.analytic("peak_time", adopters0=N1), t_star - 2.0, rtol=1e-10)
    # Without imitation dominance the rate only decreases.
    assert Bass(p=0.2, q=0.1).analytic("peak_time") < 0
    assert Bass(p=0.2, q=0.1, m=10).analytic("peak_rate") == pytest.approx(10 * 0.2)


def test_bass_validation():
    with pytest.raises(ValueError):
        Bass(p=0, q=0)
    with pytest.raises(ValueError):
        Bass(p=0.1, q=0.1, m=-1)
    with pytest.raises(ValueError):
        Bass(p=0.0, q=0.5).initial_state()
    with pytest.raises(TypeError):
        Bass(StaticGraph.from_edges(2, [(0, 1)]), p=0.1, q=0.1)


@pytest.mark.slow
def test_bass_is_mean_field_of_individual_hazard():
    """Bass's derivation: each non-adopter adopts at hazard p + q F. Simulated
    exactly (E1 Gillespie on the complete graph, F = adopted neighbours /
    (n - 1)), the adopted fraction converges to the Bass curve as n grows."""
    p, q, n, runs = 0.03, 0.38, 2000, 8
    A = sparse.csr_array(np.ones((n, n)) - np.eye(n))
    g = StaticGraph(A, directed=False)
    rule = E1.TransitionRule(2, (E1.Spontaneous(0, 1, p), E1.Induced(0, 1, 1, q)), normalize=True)
    grid = np.linspace(0, 20, 41)
    fr = np.zeros((runs, grid.size))
    for r in range(runs):
        run = E1.gillespie(g, rule, np.zeros(n, dtype=int), rng=100 + r)
        fr[r] = E1.sample_counts(run.times, run.counts, grid)[:, 1] / n
    mean, se = fr.mean(0), fr.std(0, ddof=1) / np.sqrt(runs)
    bass = Bass(p=p, q=q).analytic("cumulative", times=grid)
    z = (mean - bass) / np.maximum(se, 1e-3)
    assert np.abs(z).max() < 4.5, z
    assert np.abs(mean - bass).max() < 0.02


# =========================================================================== Gompertz
@pytest.mark.parametrize("a,b,c", [(1.0, 3.0, 0.4), (250.0, 0.5, 1.5), (10.0, 8.0, 0.2)])
def test_gompertz_matches_closed_form(a, b, c):
    model = Gompertz(a=a, b=b, c=c)
    res = model.simulate(model.initial_state(), times=T)
    np.testing.assert_allclose(res["y"], a * np.exp(-b * np.exp(-c * T)), rtol=1e-8)
    np.testing.assert_allclose(model.analytic("curve", times=T), a * np.exp(-b * np.exp(-c * T)), rtol=1e-13)
    y0 = 0.7 * a
    res = model.simulate(model.initial_state(y0=y0), times=T)
    np.testing.assert_allclose(res["y"], model.analytic("curve", times=T, y0=y0), rtol=1e-8)


def test_gompertz_inflection_at_a_over_e():
    a, b, c = 3.0, 4.0, 0.5
    model = Gompertz(a=a, b=b, c=c)
    t_star, y_star = model.analytic("inflection")
    fine = np.linspace(0, 15, 150_001)
    res = model.simulate(model.initial_state(), times=fine)
    k = np.argmax(res["rate"])
    assert abs(fine[k] - t_star) < 2e-4
    assert np.isclose(y_star, a / np.e)
    at = model.simulate(model.initial_state(), times=np.array([0.0, t_star]))
    assert np.isclose(at["y"][-1], y_star, rtol=1e-9)


def test_gompertz_validation():
    with pytest.raises(ValueError):
        Gompertz(a=1, b=0, c=1)
    with pytest.raises(ValueError):
        Gompertz(a=1, b=1, c=1).initial_state(y0=2)
