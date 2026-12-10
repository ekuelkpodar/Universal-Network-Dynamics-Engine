"""E5 point-process engine and kernels, tested with generic rules."""

import numpy as np
import pytest
from scipy import integrate, stats

from unde.core import spawn
from unde.core.events import EventHistory
from unde.core.kernels import ExponentialKernel, PowerLawKernel
from unde.engines import e5_point as E5

KERNELS = [ExponentialKernel(1.7), PowerLawKernel(c=0.4, p=2.3), PowerLawKernel(c=2.0, p=1.5)]


# =========================================================================== kernels
@pytest.mark.parametrize("k", KERNELS, ids=repr)
def test_kernel_is_a_density_with_matching_cdf_and_sampler(k):
    total, _ = integrate.quad(lambda t: float(k.pdf(t)), 0, np.inf, limit=200)
    assert total == pytest.approx(1.0, abs=1e-7)
    for t in (0.0, 0.3, 2.0, 15.0):
        val, _ = integrate.quad(lambda s: float(k.pdf(s)), 0, t, limit=200)
        assert float(k.cdf(t)) == pytest.approx(val, abs=1e-9)
    assert float(k.pdf(-1.0)) == 0.0 and float(k.cdf(-1.0)) == 0.0
    x = k.sample(np.random.default_rng(0), 20_000)
    assert stats.kstest(x, lambda t: k.cdf(t)).pvalue > 1e-3
    assert all(hasattr(k, n) for n in k.param_names)
    assert k.with_params(*k.params).params == k.params


def test_kernel_validation():
    with pytest.raises(ValueError):
        ExponentialKernel(0.0)
    with pytest.raises(ValueError):
        PowerLawKernel(c=1.0, p=1.0)


# =========================================================================== history
def test_event_history_split_and_validation():
    h = EventHistory([0.0, 0.0, 1.0, 2.5], [0, 1, 1, 0], 2, t0=0.0)
    assert h.n_history == 2 and h.observed()[0].tolist() == [1.0, 2.5]
    np.testing.assert_array_equal(h.counts(), [1, 1])
    np.testing.assert_array_equal(h.counts(observed_only=False), [2, 2])
    with pytest.raises(ValueError, match="sorted"):
        EventHistory([1.0, 0.5], [0, 0], 1)
    with pytest.raises(ValueError, match="streams"):
        EventHistory([1.0], [3], 2)


# =========================================================================== thinning
def test_thinning_homogeneous_poisson():
    mu, T = np.array([0.7, 2.0]), 50.0
    rule = E5.LinearExcitation(mu, np.zeros((2, 2)), ExponentialKernel(1.0))
    counts, gaps = [], []
    for g in spawn(0, 400):
        run = E5.thinning(rule, EventHistory.empty(2), T, rng=g)
        counts.append(run.events.counts())
        t, s = run.events.observed()
        gaps.extend(np.diff(np.r_[0.0, t[s == 1]]))
    counts = np.array(counts)
    for i in range(2):
        assert abs(counts[:, i].mean() - mu[i] * T) < 4 * np.sqrt(mu[i] * T / 400)
    assert stats.kstest(gaps, "expon", args=(0, 1 / mu[1])).pvalue > 1e-3


def test_poisson_log_likelihood_exact():
    mu, T = np.array([0.5, 1.5]), 10.0
    rule = E5.LinearExcitation(mu, np.zeros((2, 2)), ExponentialKernel(1.0))
    ev = EventHistory([0.5, 1.0, 4.0, 9.0], [0, 1, 1, 0], 2)
    expected = 2 * np.log(0.5) + 2 * np.log(1.5) - mu.sum() * T
    assert E5.log_likelihood(rule, ev, T) == pytest.approx(expected, rel=1e-12)


def _brute_force_loglik(mu, K, kernel, ev, T):
    """O(N^2) direct evaluation of the linear self-exciting log-likelihood."""
    t, s = ev.times, ev.streams
    k0 = ev.n_history
    ll = 0.0
    for k in range(k0, len(t)):
        lam = mu[s[k]] + sum(K[s[k], s[j]] * kernel.pdf(t[k] - t[j]) for j in range(k) if t[j] < t[k])
        ll += np.log(lam)
    comp = mu.sum() * (T - ev.t0)
    for j in range(len(t)):
        comp += K[:, s[j]].sum() * (kernel.cdf(T - t[j]) - kernel.cdf(ev.t0 - t[j]))
    return ll - comp


@pytest.mark.parametrize("kernel", KERNELS[:2], ids=repr)
def test_log_likelihood_matches_brute_force(kernel):
    rng = np.random.default_rng(1)
    mu = np.array([0.3, 0.8, 0.5])
    K = rng.random((3, 3)) * 0.25
    rule = E5.LinearExcitation(mu, K, kernel)
    hist = EventHistory([-1.0, -0.2], [2, 0], 3, t0=0.0)
    ev = E5.thinning(rule, hist, 30.0, rng=2).events
    assert len(ev.observed()[0]) > 20
    assert E5.log_likelihood(rule, ev, 30.0) == pytest.approx(_brute_force_loglik(mu, K, kernel, ev, 30.0), rel=1e-10)


def test_exponential_recursion_matches_generic_history_sum():
    rng = np.random.default_rng(3)
    mu, K, k = np.array([0.4, 0.6]), rng.random((2, 2)) * 0.4, ExponentialKernel(1.3)
    fast = E5.LinearExcitation(mu, K, k)
    slow = E5.LinearExcitation(mu, K, k)
    slow._exp = False  # force the generic history-sum path
    ev = E5.thinning(fast, EventHistory([-0.5], [1], 2), 40.0, rng=4).events
    assert E5.log_likelihood(fast, ev, 40.0) == pytest.approx(E5.log_likelihood(slow, ev, 40.0), rel=1e-11)
    a, b = E5.rescaled_intervals(fast, ev, 40.0), E5.rescaled_intervals(slow, ev, 40.0)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-10)


def test_modulation_and_quiescence():
    # intensity 1 per remaining unit of a population of 5, no excitation: exactly 5 events then stop
    rule = E5.LinearExcitation(1.0, np.zeros((1, 1)), ExponentialKernel(1.0),
                               modulation=lambda c: max(0.0, 5 - c.sum()))
    run = E5.thinning(rule, EventHistory.empty(1), np.inf, rng=0)
    assert run.stop_reason == "quiescent" and len(run.events) == 5


def test_thinning_max_events_and_reproducibility():
    rule = E5.LinearExcitation(1.0, np.array([[1.5]]), ExponentialKernel(1.0))  # supercritical
    run = E5.thinning(rule, EventHistory.empty(1), 1e6, rng=0, max_events=500)
    assert run.stop_reason == "max_events" and len(run.events) == 500
    a = E5.thinning(rule, EventHistory.empty(1), 5.0, rng=9).events.times
    b = E5.thinning(rule, EventHistory.empty(1), 5.0, rng=9).events.times
    np.testing.assert_array_equal(a, b)
    with pytest.raises(TypeError, match="rng"):
        E5.thinning(rule, EventHistory.empty(1), 5.0, rng=None)


def test_fit_mle_recovers_poisson_rate_with_exact_se():
    mu, T = 2.0, 500.0
    rule = E5.LinearExcitation(mu, np.zeros((1, 1)), ExponentialKernel(1.0))
    ev = E5.thinning(rule, EventHistory.empty(1), T, rng=5).events
    n = len(ev)
    res = E5.fit_mle(lambda th: E5.LinearExcitation(th[0], np.zeros((1, 1)), ExponentialKernel(1.0)),
                     ev, T, [1.0], [(1e-9, None)], ["mu"])
    assert res.theta[0] == pytest.approx(n / T, rel=1e-6)          # MLE = N / T
    assert res.se[0] == pytest.approx(np.sqrt(n) / T, rel=1e-3)    # Fisher information N / mu^2
