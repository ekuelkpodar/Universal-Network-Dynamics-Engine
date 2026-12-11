"""Synchronisation models on engine E4 (family J): Kuramoto (PM-058), the
second-order Kuramoto / swing equation (PM-117), the coupled map lattice
(PM-060) and noisy active rotators (PM-217).

Coupling convention (all three): ``A[i, j]`` is the weight of arc ``i -> j``,
so node ``i`` is driven by its in-neighbours ``j`` through ``B = A^T``.
``normalization`` scales node ``i``'s coupling sum: ``"n"`` by ``1/N``,
``"degree"`` by ``1/(weighted in-degree of i)``, ``"none"`` not at all.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate as _integrate
from scipy import optimize as _optimize
from scipy import sparse
from scipy import special as _special

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..core.rng import as_generator
from ..engines import e4_ode as E4

_NORMALIZATIONS = ("n", "degree", "none")


def order_parameter(theta) -> np.ndarray:
    """Kuramoto order parameter ``r e^{i psi} = mean_j e^{i theta_j}``, over
    the last axis (complex; ``abs`` is ``r``, ``angle`` is ``psi``)."""
    return np.exp(1j * np.asarray(theta)).mean(axis=-1)


def _times(times) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("times must be a strictly increasing array of length >= 2")
    return t


def _per_node(v, n: int, what: str) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{what} must be a finite scalar or a length-{n} array")
    return a


def _coupling(sub, normalization: str) -> tuple[sparse.csr_array, np.ndarray]:
    """``B = A^T`` and the per-node scale ``w``."""
    if normalization not in _NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {_NORMALIZATIONS}, got {normalization!r}")
    B = sparse.csr_array(sub.adjacency_transpose())
    n = B.shape[0]
    if normalization == "n":
        w = np.full(n, 1.0 / n)
    elif normalization == "degree":
        s = np.asarray(B.sum(axis=1)).ravel()
        w = np.zeros(n)
        w[s != 0] = 1.0 / s[s != 0]
    else:
        w = np.ones(n)
    return B, w


class _PhaseCoupling:
    """``c_i(theta) = w_i sum_j B_ij sin(theta_j - theta_i - alpha)`` in O(E),
    and its Jacobian. Shared by Kuramoto and the swing equation."""

    def __init__(self, B, w, alpha: float):
        self.B, self.w, self.alpha = B, w, float(alpha)
        self.ca, self.sa = np.cos(alpha), np.sin(alpha)

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        s, c = np.sin(theta), np.cos(theta)
        Bs, Bc = self.B @ s, self.B @ c
        sin_sum = c * Bs - s * Bc      # sum_j B_ij sin(theta_j - theta_i)
        cos_sum = c * Bc + s * Bs      # sum_j B_ij cos(theta_j - theta_i)
        return self.w * (sin_sum * self.ca - cos_sum * self.sa)

    def jacobian(self, theta: np.ndarray) -> sparse.csr_array:
        B = sparse.coo_array(self.B)
        i, j = B.row, B.col
        v = self.w[i] * B.data * np.cos(theta[j] - theta[i] - self.alpha)
        off = sparse.csr_array((v, (i, j)), shape=B.shape)
        diag = np.asarray(off.sum(axis=1)).ravel()
        return sparse.csr_array(off - sparse.diags_array(diag))


# =========================================================================== Kuramoto
@implements("PM-058", engine="E4")
class Kuramoto(Model):
    """Kuramoto phase oscillators, with the Sakaguchi phase lag.

    Standard form (Kuramoto, "Self-entrainment of a population of coupled
    non-linear oscillators", Lecture Notes in Physics 39, 420 (1975),
    https://doi.org/10.1007/BFb0013365; phase lag from Sakaguchi & Kuramoto,
    Prog. Theor. Phys. 76, 576 (1986), https://doi.org/10.1143/PTP.76.576;
    network form as reviewed in the workbook's Source, Acebron et al., Rev.
    Mod. Phys. 77, 137 (2005), https://doi.org/10.1103/revmodphys.77.137)::

        dtheta_i/dt = omega_i + K w_i sum_j A[j, i] sin(theta_j - theta_i - alpha)

    ``w_i`` is set by ``normalization`` (module docstring); the default
    ``"n"`` gives Kuramoto's ``K/N`` on the complete graph.

    Analytic (all-to-all, ``normalization="n"``, ``alpha = 0``, ``N -> inf``,
    frequency density ``g`` symmetric and unimodal about 0, i.e. in the
    rotating frame): ``"critical_coupling"`` - ``K_c = 2 / (pi g(0))``;
    ``"steady_order_parameter"`` - the stationary ``r`` solving Kuramoto's
    self-consistency ``1 = K int_{-pi/2}^{pi/2} cos^2(x) g(K r sin x) dx``
    (0 below ``K_c``). For the Lorentzian of width ``gamma`` these are
    ``2 gamma`` and ``sqrt(1 - 2 gamma / K)``.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset({"static"})

    def __init__(self, substrate, *, omega, K: float, alpha: float = 0.0, normalization: str = "n"):
        super().__init__(substrate)
        if not np.isfinite(K) or not np.isfinite(alpha):
            raise ValueError("K and alpha must be finite")
        self.omega = _per_node(omega, self.n, "omega")
        self.K, self.alpha, self.normalization = float(K), float(alpha), normalization
        B, w = _coupling(substrate, normalization)
        self._coupling = _PhaseCoupling(B, w, alpha)
        self.params = {"K": self.K, "alpha": self.alpha, "normalization": normalization}

    def rhs(self, t, theta):
        return self.omega + self.K * self._coupling(theta)

    def jacobian(self, theta) -> sparse.csr_array:
        return sparse.csr_array(self.K * self._coupling.jacobian(np.asarray(theta, dtype=float)))

    def initial_state(self, *, phases=None, rng=None) -> np.ndarray:
        """Explicit ``phases``, or independent uniform phases on ``[0, 2pi)`` from ``rng``."""
        if (phases is None) == (rng is None):
            raise ValueError("give exactly one of phases, rng")
        if phases is not None:
            return _per_node(phases, self.n, "phases")
        return as_generator(rng).uniform(0, 2 * np.pi, self.n)

    def simulate(self, state0, *, times, method: str = "DOP853", rtol: float = 1e-9,
                 atol: float = 1e-11) -> Result:
        """Integrate the phases (unwrapped) over ``times``."""
        x0 = _per_node(state0, self.n, "state0")
        stiff = method in ("Radau", "BDF", "LSODA")
        run = E4.integrate(self.rhs, x0, _times(times), method=method, rtol=rtol, atol=atol,
                           jac=(lambda t, x: self.jacobian(x)) if stiff else None)
        z = order_parameter(run.x)
        return Result(final_state=run.final, times=run.t, states=run.x,
                      trajectory={"r": np.abs(z), "psi": np.angle(z)},
                      meta={"params": self.params, "nfev": run.nfev, "stop": run.stop})

    def analytic(self, quantity: str, *, density_at_center: float | None = None, density=None):
        if quantity == "critical_coupling":
            if density_at_center is None or not density_at_center > 0:
                raise ValueError("give density_at_center = g(0) > 0")
            return 2.0 / (np.pi * density_at_center)
        if quantity == "steady_order_parameter":
            if self.normalization != "n" or self.alpha != 0:
                raise ValueError("the self-consistency result is for normalization='n' and alpha=0")
            if density is None:
                raise ValueError("give the frequency density g (callable, symmetric about 0)")
            K = self.K

            def h(r):
                val, _ = _integrate.quad(lambda x: np.cos(x) ** 2 * density(K * r * np.sin(x)),
                                         -np.pi / 2, np.pi / 2, epsabs=1e-13, epsrel=1e-12)
                return K * val - 1.0

            if K <= 0 or h(1e-12) <= 0:  # at or below K_c only incoherence
                return 0.0
            if h(1.0) >= 0:
                return 1.0
            return float(_optimize.brentq(h, 1e-12, 1.0, xtol=1e-14))
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== swing
@implements("PM-117", engine="E4")
class SwingEquation(Model):
    """Second-order Kuramoto model (swing equation).

    Standard form (Filatrella, Nielsen & Pedersen, "Analysis of a power grid
    using a Kuramoto-like model", Eur. Phys. J. B 61, 485 (2008),
    https://doi.org/10.1140/epjb/e2008-00098-8), in the frame rotating at the
    grid frequency::

        M_i theta_i'' + D_i theta_i' = P_i + K w_i sum_j A[j, i] sin(theta_j - theta_i)

    with inertia ``M``, damping ``D``, power injection ``P`` (generators
    ``P > 0``, consumers ``P < 0``) and coupling ``K``; ``w`` from
    ``normalization`` (default ``"none"``: raw line capacities ``K A``, as in
    power-grid models). The state is ``[theta, theta']`` (length ``2N``).

    Relation (workbook: PM-117 generalizes PM-058, zero-inertia limit): as
    ``M -> 0`` the dynamics reduce to Kuramoto with ``omega = P / D`` and
    coupling ``K / D`` (:meth:`kuramoto_limit`, scalar ``D``).

    Analytic: ``"synchronous_state"`` - a phase-locked fixed point
    (``theta' = 0``; on an undirected graph with ``normalization`` ``"none"``
    or ``"n"`` this needs ``sum(P) = 0``) found from ``theta_guess``, with the Jacobian eigenvalues. One eigenvalue
    is always 0 (global phase shift); stability is decided by the others.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset({"static"})

    def __init__(self, substrate, *, P, K: float, M=1.0, D=1.0, normalization: str = "none"):
        super().__init__(substrate)
        n = self.n
        self.P = _per_node(P, n, "P")
        self.M = _per_node(M, n, "M")
        self.D = _per_node(D, n, "D")
        if np.any(self.M <= 0) or np.any(self.D < 0):
            raise ValueError("inertia must be positive and damping non-negative")
        if not np.isfinite(K):
            raise ValueError("K must be finite")
        self.K, self.normalization = float(K), normalization
        B, w = _coupling(substrate, normalization)
        self._coupling = _PhaseCoupling(B, w, 0.0)
        self.params = {"K": self.K, "normalization": normalization}

    def rhs(self, t, x):
        n = self.n
        theta, nu = x[:n], x[n:]
        acc = (self.P - self.D * nu + self.K * self._coupling(theta)) / self.M
        return np.concatenate([nu, acc])

    def jacobian(self, x) -> sparse.csr_array:
        n = self.n
        Jc = sparse.diags_array(1.0 / self.M) @ (self.K * self._coupling.jacobian(np.asarray(x[:n], dtype=float)))
        I = sparse.eye_array(n)
        Z = sparse.csr_array((n, n))
        return sparse.csr_array(sparse.block_array([[Z, I], [Jc, sparse.diags_array(-self.D / self.M)]]))

    def initial_state(self, *, theta=None, velocity=None, rng=None) -> np.ndarray:
        """Phases (explicit, or uniform from ``rng``) and velocities (0 by default)."""
        if (theta is None) == (rng is None):
            raise ValueError("give exactly one of theta, rng")
        th = _per_node(theta, self.n, "theta") if theta is not None else as_generator(rng).uniform(0, 2 * np.pi, self.n)
        nu = np.zeros(self.n) if velocity is None else _per_node(velocity, self.n, "velocity")
        return np.concatenate([th, nu])

    def simulate(self, state0, *, times, method: str = "DOP853", rtol: float = 1e-9,
                 atol: float = 1e-11) -> Result:
        x0 = np.asarray(state0, dtype=float)
        if x0.shape != (2 * self.n,):
            raise ValueError(f"state0 must have length 2N = {2 * self.n}")
        stiff = method in ("Radau", "BDF", "LSODA")
        run = E4.integrate(self.rhs, x0, _times(times), method=method, rtol=rtol, atol=atol,
                           jac=(lambda t, x: self.jacobian(x)) if stiff else None)
        theta = run.x[:, : self.n]
        return Result(final_state=run.final, times=run.t, states=run.x,
                      trajectory={"r": np.abs(order_parameter(theta)),
                                  "mean_frequency": run.x[:, self.n:].mean(axis=1)},
                      meta={"params": self.params, "nfev": run.nfev, "stop": run.stop})

    def kuramoto_limit(self) -> Kuramoto:
        """The zero-inertia limit: Kuramoto with ``omega = P/D``, ``K/D``."""
        if not np.all(self.D == self.D[0]) or self.D[0] == 0:
            raise ValueError("the Kuramoto limit needs a uniform, positive damping D")
        d = self.D[0]
        return Kuramoto(self.substrate, omega=self.P / d, K=self.K / d, normalization=self.normalization)

    def analytic(self, quantity: str, *, theta_guess=None):
        if quantity == "synchronous_state":
            n = self.n
            th0 = np.zeros(n) if theta_guess is None else _per_node(theta_guess, n, "theta_guess")
            fp = E4.fixed_point(lambda x: self.rhs(0.0, x), np.concatenate([th0, np.zeros(n)]),
                                jac=lambda x: self.jacobian(x).toarray(), method="lm")
            if not fp.converged:
                raise ValueError(f"no phase-locked state found from theta_guess (residual {fp.residual:.2e})")
            return fp
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== CML
@implements("PM-060", engine="E4")
class CoupledMapLattice(Model):
    """Coupled map lattice.

    Standard form (Kaneko, "Period-doubling of kink-antikink patterns,
    quasiperiodicity in antiferro-like structures and spatial intermittency
    in coupled logistic lattice", Prog. Theor. Phys. 72, 480 (1984),
    https://doi.org/10.1143/ptp.72.480), on a graph::

        x_i(n+1) = (1 - eps) f(x_i(n)) + eps sum_j P_ij f(x_j(n))

    with ``P = D_in^{-1} A^T`` (average over in-neighbours). On a ring this is
    Kaneko's diffusive coupling ``(eps/2)[f(x_{i-1}) + f(x_{i+1})]``. The local
    map is Kaneko's logistic ``f(x) = 1 - a x^2`` (give ``a``), or any smooth
    ``local_map`` with its derivative ``local_derivative``.

    Analytic: ``"transverse_exponents"`` - for the synchronised state
    ``x_i = s(n)``, the growth rates of perturbations along each non-uniform
    eigenvector of ``P``: ``lambda + ln|1 - eps (1 - nu_k)|`` with ``nu_k`` the
    eigenvalues of ``P`` other than the leading 1 and ``lambda`` the local
    map's Lyapunov exponent (``ln 2`` exactly for ``a = 2``; otherwise give
    ``local_exponent``). Synchrony is linearly stable iff all are negative.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset({"static"})

    def __init__(self, substrate, *, epsilon: float, a: float | None = None,
                 local_map=None, local_derivative=None):
        super().__init__(substrate)
        if not (0 <= epsilon <= 1):
            raise ValueError("epsilon must lie in [0, 1]")
        if (a is None) == (local_map is None):
            raise ValueError("give exactly one of a (logistic 1 - a x^2) or local_map")
        if a is not None:
            if not np.isfinite(a):
                raise ValueError("a must be finite")
            self.f = lambda x: 1.0 - a * x * x
            self.fprime = lambda x: -2.0 * a * x
        else:
            if local_derivative is None:
                raise ValueError("a custom local_map needs local_derivative")
            self.f, self.fprime = local_map, local_derivative
        self.a, self.epsilon = (None if a is None else float(a)), float(epsilon)
        B = sparse.csr_array(substrate.adjacency_transpose())
        if (B.data < 0).any():
            raise ValueError("coupling weights must be non-negative")
        s = np.asarray(B.sum(axis=1)).ravel()
        if np.any(s == 0):
            raise ValueError("every node needs at least one in-neighbour")
        self.P = sparse.csr_array(sparse.diags_array(1.0 / s) @ B)
        self.params = {"epsilon": self.epsilon, "a": self.a}

    def step(self, x: np.ndarray) -> np.ndarray:
        fx = self.f(x)
        return (1 - self.epsilon) * fx + self.epsilon * (self.P @ fx)

    def jvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        dv = self.fprime(x) * v
        return (1 - self.epsilon) * dv + self.epsilon * (self.P @ dv)

    def initial_state(self, *, x=None, rng=None, low: float = -1.0, high: float = 1.0) -> np.ndarray:
        """Explicit ``x``, or independent uniform values on ``[low, high)`` from ``rng``."""
        if (x is None) == (rng is None):
            raise ValueError("give exactly one of x, rng")
        if x is not None:
            return _per_node(x, self.n, "x")
        return as_generator(rng).uniform(low, high, self.n)

    def simulate(self, state0, *, n_steps: int, record_every: int = 1) -> Result:
        run = E4.iterate_map(self.step, _per_node(state0, self.n, "state0"), n_steps, record_every=record_every)
        return Result(final_state=run.final, times=run.steps, states=run.x,
                      trajectory={"mean": run.x.mean(axis=1), "spread": run.x.std(axis=1)},
                      meta={"params": self.params})

    def lyapunov(self, state0, v0, *, n_steps: int, n_transient: int = 0) -> float:
        """Largest Lyapunov exponent seen by tangent vector ``v0`` (E4.map_lyapunov)."""
        return E4.map_lyapunov(self.step, self.jvp, state0, v0, n_steps, n_transient=n_transient)

    def analytic(self, quantity: str, *, local_exponent: float | None = None):
        if quantity == "transverse_exponents":
            if local_exponent is None:
                if self.a != 2.0:
                    raise ValueError("give local_exponent (known exactly only for a = 2: ln 2)")
                local_exponent = np.log(2.0)
            nu = np.linalg.eigvals(self.P.toarray())
            k = int(np.argmin(np.abs(nu - 1.0)))  # the uniform mode
            nu = np.delete(nu, k)
            with np.errstate(divide="ignore"):
                ex = local_exponent + np.log(np.abs(1 - self.epsilon * (1 - nu)))
            return np.sort(ex.real)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== active rotators
@implements("PM-217", engine="E4")
class ActiveRotators(Model):
    """Noisy active rotators.

    Standard form (Shinomoto & Kuramoto, "Phase transitions in active rotator
    systems", Prog. Theor. Phys. 75, 1105 (1986),
    https://doi.org/10.1143/ptp.75.1105), on a network::

        dphi_i = [omega_i - a sin(phi_i) + K w_i sum_j A[j, i] sin(phi_j - phi_i)] dt + sqrt(2 D) dW_i

    Excitability ``a`` (the workbook's name; Shinomoto-Kuramoto call it
    ``b``): an isolated noise-free unit with ``a > |omega|`` rests at a fixed
    point and is excitable, with ``a < |omega|`` it rotates with period
    ``2 pi / sqrt(omega^2 - a^2)``. ``D`` is the noise intensity
    (``<eta_i(t) eta_j(s)> = 2 D delta_ij delta(t - s)``); ``w`` from
    ``normalization`` (module docstring; default ``"n"``, the paper's ``K/N``).
    With ``a = 0`` and identical ``omega`` this is the noisy Kuramoto model.
    Integrated with Euler-Maruyama on E4 (additive noise: strong order 1).

    Analytic:

    * ``"noise_free_period"`` - ``2 pi / sqrt(omega^2 - a^2)`` (``inf`` if excitable).
    * ``"mean_frequency"`` - mean rotation rate of an uncoupled unit with
      noise (``K = 0``): overdamped motion in the tilted periodic potential
      ``U = -a cos(phi) - omega phi`` (Risken, The Fokker-Planck Equation,
      Sec. 11.4)::

          v = 2 pi D (1 - e^{-2 pi omega / D}) / int_0^{2pi} int_0^{2pi}
              exp([a cos(x - y) - a cos(x) - omega y] / D) dy dx

    * ``"critical_coupling"`` / ``"steady_order_parameter"`` - for ``a = 0``,
      identical ``omega``, all-to-all ``K/N`` and ``N -> inf`` (Sakaguchi,
      Prog. Theor. Phys. 79, 39 (1988), https://doi.org/10.1143/PTP.79.39):
      the incoherent state loses stability at ``K_c = 2 D``; above it
      ``r = I_1(K r / D) / I_0(K r / D)``.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset({"static"})

    def __init__(self, substrate, *, a: float, K: float, D: float, omega=1.0, normalization: str = "n"):
        super().__init__(substrate)
        if not (np.isfinite(a) and a >= 0):
            raise ValueError("excitability a must be finite and non-negative")
        if not (np.isfinite(D) and D >= 0) or not np.isfinite(K):
            raise ValueError("D must be finite and non-negative, K finite")
        self.omega = _per_node(omega, self.n, "omega")
        self.a, self.K, self.D, self.normalization = float(a), float(K), float(D), normalization
        B, w = _coupling(substrate, normalization)
        self._coupling = _PhaseCoupling(B, w, 0.0)
        self.params = {"a": self.a, "K": self.K, "D": self.D, "normalization": normalization}

    def drift(self, t, phi):
        return self.omega - self.a * np.sin(phi) + self.K * self._coupling(phi)

    def initial_state(self, *, phases=None, rng=None) -> np.ndarray:
        """Explicit ``phases``, or independent uniform phases on ``[0, 2pi)`` from ``rng``."""
        if (phases is None) == (rng is None):
            raise ValueError("give exactly one of phases, rng")
        if phases is not None:
            return _per_node(phases, self.n, "phases")
        return as_generator(rng).uniform(0, 2 * np.pi, self.n)

    def simulate(self, state0, *, times, dt: float, rng) -> Result:
        """Euler-Maruyama with step ``dt`` (refined to divide each output
        interval); phases are unwrapped."""
        x0 = _per_node(state0, self.n, "state0")
        run = E4.integrate_sde(self.drift, np.sqrt(2 * self.D), x0, _times(times), dt=dt, rng=rng)
        z = order_parameter(run.x)
        return Result(final_state=run.x[-1], times=run.t, states=run.x,
                      trajectory={"r": np.abs(z), "psi": np.angle(z)},
                      meta={"params": self.params, "n_steps": run.n_steps, "dt": dt})

    def _uniform_omega(self) -> float:
        if not np.all(self.omega == self.omega[0]):
            raise ValueError("this result needs identical omega")
        return float(self.omega[0])

    def analytic(self, quantity: str):
        w, a, D, K = self._uniform_omega(), self.a, self.D, self.K
        if quantity == "noise_free_period":
            return 2 * np.pi / np.sqrt(w * w - a * a) if abs(w) > a else np.inf
        if quantity == "mean_frequency":
            if D == 0:
                return np.sign(w) * np.sqrt(w * w - a * a) if abs(w) > a else 0.0
            inner = lambda y, x: np.exp((a * np.cos(x - y) - a * np.cos(x) - w * y) / D)  # noqa: E731
            den, _ = _integrate.dblquad(inner, 0, 2 * np.pi, 0, 2 * np.pi, epsabs=0, epsrel=1e-11)
            return float(2 * np.pi * D * (-np.expm1(-2 * np.pi * w / D)) / den)
        if quantity in ("critical_coupling", "steady_order_parameter"):
            if a != 0 or self.normalization != "n":
                raise ValueError("this result is for a = 0 (noisy Kuramoto) with normalization='n'")
            if quantity == "critical_coupling":
                return 2 * D
            if K <= 2 * D:
                return 0.0
            if D == 0:
                return 1.0
            f = lambda r: _special.i1(K * r / D) / _special.i0(K * r / D) - r  # noqa: E731
            return float(_optimize.brentq(f, 1e-9, 1.0 - 1e-15, xtol=1e-14))
        raise ValueError(f"unknown analytic quantity {quantity!r}")
