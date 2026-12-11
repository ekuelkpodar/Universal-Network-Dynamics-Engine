"""Engines: reusable numerical solvers that models plug rules into.

Module names follow the Engines tab codes (E1, E2, E3, ...).
"""

from . import e1_discrete, e2_monotone, e3_linear, e4_ode, e5_point

__all__ = ["e1_discrete", "e2_monotone", "e3_linear", "e4_ode", "e5_point"]
