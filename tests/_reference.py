"""Small, self-contained numerical references for tests.

These exist because scipy.stats / scipy.integrate / scipy.optimize are broken
in the development environment (mixed scipy 1.16.3/1.17.1 install). They are
deliberately simple so they can be checked by eye.
"""

import numpy as np


def ks_pvalue(sample, cdf) -> float:
    """One-sample Kolmogorov-Smirnov test p-value (asymptotic, Stephens' correction)."""
    x = np.sort(np.asarray(sample, dtype=float))
    n = x.size
    F = cdf(x)
    i = np.arange(1, n + 1)
    D = max(np.max(i / n - F), np.max(F - (i - 1) / n))
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * D
    k = np.arange(1, 101)
    p = 2 * np.sum((-1.0) ** (k - 1) * np.exp(-2 * k**2 * lam**2))
    return float(np.clip(p, 0.0, 1.0))


def expon_cdf(rate):
    return lambda x: 1.0 - np.exp(-rate * x)


def rk4(f, y0, t_grid, substeps=200):
    """Classical fixed-step RK4 on ``t_grid`` with ``substeps`` steps between grid points."""
    y = np.asarray(y0, dtype=float)
    out = [y.copy()]
    for t0, t1 in zip(t_grid[:-1], t_grid[1:]):
        h = (t1 - t0) / substeps
        t = t0
        for _ in range(substeps):
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h / 2 * k1)
            k3 = f(t + h / 2, y + h / 2 * k2)
            k4 = f(t + h, y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += h
        out.append(y.copy())
    return np.asarray(out)


def bisect(f, a, b, tol=1e-14):
    fa = f(a)
    assert fa * f(b) < 0, "root not bracketed"
    while b - a > tol:
        m = 0.5 * (a + b)
        fm = f(m)
        if fa * fm <= 0:
            b = m
        else:
            a, fa = m, fm
    return 0.5 * (a + b)
