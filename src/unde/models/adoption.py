"""Aggregate adoption curves on engine E4 (family C): Bass diffusion (PM-024)
and the Gompertz curve (PM-026). Both are population-level: the workbook lists
no substrate for either."""

from __future__ import annotations

import numpy as np

from ..core.binding import implements
from ..core.model import Capability, Model, Result
from ..engines import e4_ode as E4


def _times(times) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("times must be a strictly increasing array of length >= 2")
    return t


# =========================================================================== Bass
@implements("PM-024", engine="E4")
class Bass(Model):
    """Bass diffusion model.

    Standard form (Bass, "A new product growth for model consumer durables",
    Management Science 15, 215 (1969), https://doi.org/10.1287/mnsc.15.5.215).
    The adoption hazard of a non-adopter is ``p + q F`` with ``F = N / m``::

        dN/dt = (p + q N / m) (m - N)

    with coefficient of innovation ``p`` (external influence), coefficient of
    imitation ``q`` (internal influence) and market potential ``m``.

    With ``p = 0`` this is logistic growth at rate ``q`` (the limit the
    workbook's mechanism text names); with ``q = 0`` it is pure external
    adoption, ``F = 1 - (1 - F0) e^{-p t}``.

    Analytic (exact, any ``N0``): ``"cumulative"`` - ``N(t)`` from
    ``(1 - F) / (p + q F) = (1 - F0) / (p + q F0) * exp(-(p + q) t)``, which for
    ``F0 = 0`` is Bass's ``F = (1 - e^{-(p+q)t}) / (1 + (q/p) e^{-(p+q)t})``;
    ``"peak_time"`` - when the adoption rate peaks (``F = (q - p) / (2q)``;
    ``ln(q/p)/(p+q)`` from ``F0 = 0``; negative if the peak lies before the
    start, ``-inf`` if ``q = 0``); ``"peak_rate"`` - the largest adoption rate
    from ``t = 0`` on: ``m (p + q)^2 / (4 q)``, or the initial rate if the peak
    lies before the start.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset()

    def __init__(self, *, p: float, q: float, m: float = 1.0):
        super().__init__(None)
        if not (np.isfinite(p) and p >= 0 and np.isfinite(q) and q >= 0) or p + q == 0:
            raise ValueError("p and q must be finite, non-negative and not both zero")
        if not (np.isfinite(m) and m > 0):
            raise ValueError("market potential m must be positive")
        self.p, self.q, self.m = float(p), float(q), float(m)
        self.params = {"p": self.p, "q": self.q, "m": self.m}

    @property
    def n(self) -> int:
        return 1

    def rhs(self, t, x):
        N = x[0]
        return np.array([(self.p + self.q * N / self.m) * (self.m - N)])

    def initial_state(self, *, adopters: float = 0.0) -> np.ndarray:
        if not (0 <= adopters <= self.m):
            raise ValueError("initial adopters must lie in [0, m]")
        if self.p == 0 and adopters == 0:
            raise ValueError("with p = 0 nobody ever adopts from N0 = 0; give adopters > 0")
        return np.array([float(adopters)])

    def simulate(self, state0, *, times, rtol: float = 1e-10, atol: float = 1e-12) -> Result:
        """Integrate from ``state0`` (``[N0]``) over ``times``."""
        x0 = np.asarray(state0, dtype=float)
        if x0.shape != (1,):
            raise ValueError("state0 must be [N0]")
        run = E4.integrate(self.rhs, x0, _times(times), rtol=rtol, atol=atol * self.m)
        N = run.x[:, 0]
        rate = (self.p + self.q * N / self.m) * (self.m - N)
        return Result(final_state=run.final, times=run.t, states=run.x,
                      trajectory={"adopters": N, "adoption_rate": rate},
                      meta={"params": self.params, "nfev": run.nfev, "stop": run.stop})

    def analytic(self, quantity: str, *, times=None, adopters0: float = 0.0):
        p, q, m = self.p, self.q, self.m
        F0 = adopters0 / m
        if not (0 <= F0 <= 1):
            raise ValueError("adopters0 must lie in [0, m]")
        r = p + q
        if quantity == "cumulative":
            t = np.asarray(times, dtype=float)
            if F0 == 1:
                return np.full_like(t, m)
            if p == 0 and F0 == 0:
                return np.zeros_like(t)
            C = (1 - F0) / (p + q * F0) * np.exp(-r * t)
            return m * (1 - C * p) / (1 + C * q)
        if quantity == "peak_time":
            if q == 0:
                return -np.inf
            Fs = (q - p) / (2 * q)
            if p == 0 and F0 == 0:
                raise ValueError("with p = 0 the process needs adopters0 > 0")
            C0 = (1 - F0) / (p + q * F0)
            Cs = (1 - Fs) / (p + q * Fs)
            return float(np.log(C0 / Cs) / r)
        if quantity == "peak_rate":
            if q == 0 or F0 >= (q - p) / (2 * q):  # rate only decreases from t = 0
                return m * (p + q * F0) * (1 - F0)
            return m * r ** 2 / (4 * q)
        raise ValueError(f"unknown analytic quantity {quantity!r}")


# =========================================================================== Gompertz
@implements("PM-026", engine="E4")
class Gompertz(Model):
    """Gompertz curve.

    Standard growth-curve form (Winsor, "The Gompertz curve as a growth
    curve", PNAS 18, 1 (1932), https://doi.org/10.1073/pnas.18.1.1), written
    in the workbook's parameters ``a, b, c``::

        y(t) = a exp(-b e^{-c t}),     equivalently   dy/dt = c y ln(a / y)

    with asymptote ``a``, displacement ``b`` (so ``y(0) = a e^{-b}``) and rate
    ``c``. Growth is asymmetric: the inflection is at ``y = a / e`` (37 % of
    the asymptote, versus 50 % for the logistic), at ``t = ln(b) / c``.

    The workbook's Source (Gompertz, Phil. Trans. R. Soc. 115, 513 (1825),
    https://doi.org/10.1098/rstl.1825.0026) is the law of mortality: hazard
    ``B q^x`` and survivors ``l_x = d g^{q^x}``. That survival curve is this
    double exponential with time reversed; its use as a growth/adoption curve
    is the later reading cited above.

    Analytic (exact): ``"curve"`` - ``y(t)`` from any ``y0`` in ``(0, a]``
    (``ln(y/a) = ln(y0/a) e^{-c t}``); ``"inflection"`` - ``(t*, a/e)``.
    """

    capabilities = frozenset({Capability.ANALYTIC})
    substrate_kinds = frozenset()

    def __init__(self, *, a: float, b: float, c: float):
        super().__init__(None)
        if not (np.isfinite(a) and a > 0 and np.isfinite(b) and b > 0 and np.isfinite(c) and c > 0):
            raise ValueError("a, b and c must be finite and positive")
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.params = {"a": self.a, "b": self.b, "c": self.c}

    @property
    def n(self) -> int:
        return 1

    def rhs(self, t, x):
        y = x[0]
        return np.array([self.c * y * np.log(self.a / y)])

    def initial_state(self, *, y0: float | None = None) -> np.ndarray:
        """``a e^{-b}`` (the curve's value at ``t = 0``) unless ``y0`` is given."""
        y = self.a * np.exp(-self.b) if y0 is None else float(y0)
        if not (0 < y <= self.a):
            raise ValueError("y0 must lie in (0, a]")
        return np.array([y])

    def simulate(self, state0, *, times, rtol: float = 1e-10, atol: float = 1e-14) -> Result:
        x0 = np.asarray(state0, dtype=float)
        if x0.shape != (1,) or not (0 < x0[0] <= self.a):
            raise ValueError("state0 must be [y0] with 0 < y0 <= a")
        run = E4.integrate(self.rhs, x0, _times(times), rtol=rtol, atol=atol * self.a)
        y = run.x[:, 0]
        return Result(final_state=run.final, times=run.t, states=run.x,
                      trajectory={"y": y, "rate": self.c * y * np.log(self.a / y)},
                      meta={"params": self.params, "nfev": run.nfev, "stop": run.stop})

    def analytic(self, quantity: str, *, times=None, y0: float | None = None):
        if quantity == "curve":
            y0 = self.initial_state(y0=y0)[0]
            t = np.asarray(times, dtype=float)
            return self.a * np.exp(np.log(y0 / self.a) * np.exp(-self.c * t))
        if quantity == "inflection":
            return float(np.log(self.b) / self.c), self.a / np.e
        raise ValueError(f"unknown analytic quantity {quantity!r}")
