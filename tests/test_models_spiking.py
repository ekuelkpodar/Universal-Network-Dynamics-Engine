"""PM-062 pulse-coupled oscillators and PM-071 LIF networks on the E5 event queue."""

import numpy as np
import pytest
from scipy import sparse

from unde.engines import e5_point as E5
from unde.models import LIFNetwork, PulseCoupledOscillators
from unde.substrates import StaticGraph


def complete(N):
    return StaticGraph(sparse.csr_array(np.ones((N, N)) - np.eye(N)), directed=False)


def empty(N):
    return StaticGraph(sparse.csr_array((N, N)), directed=False)


def groups(times):
    """Sizes of groups of exactly simultaneous spikes, in time order."""
    _, idx, cnt = np.unique(times, return_index=True, return_counts=True)
    return cnt[np.argsort(idx)]


# =========================================================================== PM-062
def test_uncoupled_oscillators_fire_on_schedule():
    m = PulseCoupledOscillators(complete(4), eps=0.0, b=2.0)
    phi0 = np.array([0.1, 0.5, 0.75, 0.0])
    res = m.simulate(phi0, T=3.5, t_eval=[0.3, 2.95])
    for i in range(4):
        expect = (1 - phi0[i]) + np.arange(4)
        expect = expect[expect <= 3.5]
        np.testing.assert_allclose(res.times[res["unit"] == i], expect, atol=1e-12)
    np.testing.assert_allclose(res.states, np.mod(phi0[None, :] + np.array([[0.3], [2.95]]), 1), atol=1e-12)


def test_two_oscillators_follow_mirollo_strogatz_firing_map():
    """psi_k = phase of the silent unit just after spike k; psi_{k+1} = h(psi_k)
    exactly until absorption, after which both fire together forever."""
    m = PulseCoupledOscillators(complete(2), eps=0.03, b=2.0)
    res = m.simulate(np.array([0.0, 0.37]), T=60)
    t, u = res.times, res["unit"]
    k = 0
    psis = []
    while k + 1 < len(t) and t[k + 1] > t[k]:
        assert u[k + 1] != u[k]
        psis.append(1 - (t[k + 1] - t[k]))
        k += 1
    assert len(psis) > 5
    for a, b in zip(psis[:-1], psis[1:]):
        assert abs(m.analytic("firing_map", phi=a) - b) < 1e-12
    assert m.analytic("firing_map", phi=psis[-1]) == 1.0          # the next step absorbs
    assert np.all(groups(t[k:]) == 2)                              # synchronised from then on
    np.testing.assert_allclose(np.diff(np.unique(t[k:])), 1.0, atol=1e-12)


def test_all_to_all_concave_oscillators_synchronise():
    """Mirollo-Strogatz theorem: concave f (b > 0), eps > 0 -> full synchrony."""
    N = 20
    m = PulseCoupledOscillators(complete(N), eps=0.01, b=3.0)
    res = m.simulate(m.initial_state(rng=1), T=80)
    sizes = groups(res.times)
    assert sizes[0] < N and sizes[-1] == N
    assert np.all(sizes[np.argmax(sizes == N):] == N)


def test_pco_validation():
    with pytest.raises(ValueError):
        PulseCoupledOscillators(complete(3), eps=0.1)
    with pytest.raises(ValueError):
        PulseCoupledOscillators(complete(3), eps=0.1, phase_curve=(lambda p: p, lambda x: 2 * x))
    neg = StaticGraph(sparse.csr_array(np.array([[0, -1.0], [1.0, 0]])), directed=True)
    with pytest.raises(ValueError):
        PulseCoupledOscillators(neg, eps=0.1, b=1.0)


# =========================================================================== PM-071
def test_lif_constant_drive_isi_and_subthreshold():
    m = LIFNetwork(empty(2), tau=20.0, theta=20.0, v_reset=10.0, t_ref=2.0, mu=np.array([25.0, 19.0]))
    res = m.simulate(np.array([10.0, 10.0]), T=500)
    isi = m.analytic("isi")
    assert np.isclose(isi[0], 2.0 + 20 * np.log(15 / 5)) and isi[1] == np.inf
    s0 = res.times[res["unit"] == 0]
    assert np.isclose(s0[0], 20 * np.log(15 / 5), atol=1e-12)
    np.testing.assert_allclose(np.diff(s0), isi[0], atol=1e-10)
    assert not np.any(res["unit"] == 1)
    assert np.isclose(res.final_state[1], 19 + (10 - 19) * np.exp(-500 / 20), atol=1e-10)


def test_lif_delays_and_refractory_loss():
    """0 and 2 are identical driven neurons. 0 -> 1 (25 mV, delay 1.5) makes 1
    fire on arrival; 2 -> 1 (5 mV, delay 2.0) arrives 0.5 later, inside 1's
    refractory period (2.0), and is lost. 1 -> 3 (25 mV, delay 1.5) chains on."""
    A = np.zeros((4, 4))
    A[0, 1], A[2, 1], A[1, 3] = 25.0, 5.0, 25.0
    g = StaticGraph(sparse.csr_array(A), directed=True)
    delays = np.zeros(3)
    order = sparse.csr_array(A)  # CSR data order: (0,1), (1,3), (2,1)
    rows = np.repeat(np.arange(4), np.diff(order.indptr))
    for k, (i, j) in enumerate(zip(rows, order.indices)):
        delays[k] = 2.0 if (i, j) == (2, 1) else 1.5
    mu = np.array([25.0, 0.0, 25.0, 0.0])
    m = LIFNetwork(g, tau=20.0, theta=20.0, v_reset=10.0, t_ref=2.0, mu=mu, delay=delays)
    t0 = 20 * np.log(25 / 5)
    res = m.simulate(np.zeros(4), T=t0 + 4.6, t_eval=[t0 + 3.0, t0 + 4.5])
    np.testing.assert_allclose(res.times[res["unit"] == 1], [t0 + 1.5], atol=1e-12)
    np.testing.assert_allclose(res.times[res["unit"] == 3], [t0 + 3.0], atol=1e-12)
    np.testing.assert_allclose(res.times[res["unit"] == 0], [t0], atol=1e-12)
    assert res.states[0, 1] == 10.0                                    # clamped at reset
    assert np.isclose(res.states[1, 1], 10.0 * np.exp(-1.0 / 20))      # 5 mV pulse was lost


def test_lif_subthreshold_moments_campbell():
    """Poisson input only, threshold out of reach: mean and variance of V(t)."""
    N, J, nu, tau = 4000, 0.5, 1.0, 20.0
    m = LIFNetwork(empty(N), tau=tau, theta=1e9, v_reset=0.0, external_rate=nu, external_weight=J)
    t = np.array([5.0, 40.0])
    res = m.simulate(np.zeros(N), T=40.0, rng=3, t_eval=t)
    mean, var = m.analytic("subthreshold_moments", t=t, v0=0.0)
    for k in range(2):
        v, mk, vk = res.states[k], mean[k, 0], var[k, 0]
        assert abs(v.mean() - mk) < 4 * np.sqrt(vk / N)
        # SE of the sample variance: sqrt((mu4 - var^2) / N); shot noise has
        # fourth cumulant kappa4 = J^4 nu tau (1 - e^{-4t/tau}) / 4, so mu4 = 3 var^2 + kappa4.
        k4 = J ** 4 * nu * tau * (1 - np.exp(-4 * t[k] / tau)) / 4
        assert abs(v.var(ddof=1) - vk) < 4 * np.sqrt((2 * vk ** 2 + k4) / N)
    assert len(res.times) == 0


def test_lif_is_peskin_case_of_mirollo_strogatz():
    """With v_reset = 0, t_ref = 0 and drive mu > theta, an all-to-all LIF
    network is Mirollo-Strogatz's oscillator network with
    f(phi) = (1 - e^{-gamma phi}) / (1 - e^{-gamma}), gamma = T0 / tau,
    eps = J / theta and time in units of the free period T0. Spike trains agree."""
    N, tau, theta, mu, J = 12, 1.0, 1.0, 1.4, 0.015
    T0 = tau * np.log(mu / (mu - theta))
    gam = T0 / tau
    c = -np.expm1(-gam)
    f = lambda p: -np.expm1(-gam * p) / c          # noqa: E731
    g = lambda x: -np.log1p(-x * c) / gam          # noqa: E731
    lif = LIFNetwork(StaticGraph(J * complete(N).adjacency(), directed=False), tau=tau, theta=theta,
                     v_reset=0.0, t_ref=0.0, mu=mu)
    v0 = lif.initial_state(rng=5)
    pco = PulseCoupledOscillators(complete(N), eps=J / theta, phase_curve=(f, g))
    a = lif.simulate(v0, T=40 * T0)
    b = pco.simulate(g(v0 / theta), T=40.0)
    assert len(a.times) == len(b.times) > 100
    np.testing.assert_allclose(a.times / T0, b.times, atol=1e-9)
    assert groups(b.times)[-1] == N  # and they end synchronised (concave f)
    for ta in np.unique(b.times)[:50]:
        assert set(a["unit"][np.isclose(a.times / T0, ta, atol=1e-9)]) == set(b["unit"][b.times == ta])


def test_lif_validation_and_reproducibility():
    with pytest.raises(ValueError):
        LIFNetwork(empty(2), tau=20, theta=10, v_reset=10)
    m = LIFNetwork(empty(3), tau=20, theta=20, v_reset=10, external_rate=0.5, external_weight=2.0)
    with pytest.raises(TypeError):
        m.simulate(np.zeros(3), T=10)
    a, b = m.simulate(np.zeros(3), T=200, rng=1), m.simulate(np.zeros(3), T=200, rng=1)
    np.testing.assert_array_equal(a.times, b.times)
    with pytest.raises(ValueError):
        m.initial_state(v=[0, 0, 25])


def test_event_queue_max_spikes_and_delay_validation():
    m = PulseCoupledOscillators(complete(3), eps=0.0, b=1.0)
    res = m.simulate(np.array([0.0, 0.2, 0.4]), T=100, max_spikes=7)
    assert res.meta["stop"] == "max_spikes" and len(res.times) == 7
    bad = LIFNetwork(complete(2), tau=1.0, theta=1.0, v_reset=0.0, mu=2.0, delay=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        bad.simulate(np.zeros(2), T=1.0)
    assert E5.event_queue  # the engine entry point used by both models
