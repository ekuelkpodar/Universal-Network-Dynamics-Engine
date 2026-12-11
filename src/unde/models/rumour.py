"""Rumour spreading on engine E1: the Maki-Thompson model (PM-008)."""

from __future__ import annotations

import numpy as np
from scipy.special import lambertw

from ..core.binding import implements
from ..core.model import Capability
from ..core.rng import RngLike
from ..core.state import seed_mask
from ..engines import e1_discrete as E1
from .compartmental import _MarkovEpidemic, _nonneg


@implements("PM-008", engine="E1")
class MakiThompson(_MarkovEpidemic):
    """Maki-Thompson rumour model on an undirected network.

    Standard form (Maki & Thompson, *Mathematical Models and Applications*,
    1973; on networks, Moreno, Nekovee & Pacheco, Phys. Rev. E 69, 066130
    (2004), https://doi.org/10.1103/physreve.69.066130). States: ignorant
    X=0, spreader Y=1, stifler Z=2. Each spreader contacts each neighbour
    ``j`` (edge weight ``A[i, j]``): an ignorant contact becomes a spreader at
    rate ``lam`` per unit weight; a contact that already knows the rumour
    (spreader or stifler) makes the *initiating* spreader a stifler at rate
    ``alpha`` per unit weight. So ``X -> Y`` at ``lam * sum_j A[j, i] [x_j = Y]``
    and ``Y -> Z`` at ``alpha * sum_j A[i, j] [x_j in {Y, Z}]``. A spreader
    pair does not stifle both at once (that is Daley-Kendall, PM-007). The
    stifling rate uses ``i``'s own contacts, so the graph must be undirected.

    With ``lam = alpha`` on the complete graph this is the classical model,
    whose ignorant fraction tends to 0.2032 (Sudbury 1985).

    Analytic: ``"final_ignorant_fraction"`` - homogeneous mean field with
    initial spreader fraction ``y0`` (rest ignorant): ``x_inf`` solves
    ``ln(x/x0) = -(lam/alpha)(1 - x) - (x0 - x)``, i.e.
    ``x_inf = -W0(-c x0 exp(-lam/alpha - x0)) / c`` with ``c = 1 + lam/alpha``.
    (It depends only on ``lam / alpha``, not on the degree.)
    """

    compartments = ("X", "Y", "Z")
    capabilities = frozenset({Capability.ANALYTIC})

    def __init__(self, substrate, *, lam: float, alpha: float):
        super().__init__(substrate)
        if substrate.directed:
            raise ValueError("Maki-Thompson needs an undirected graph (stifling uses the spreader's own contacts)")
        self._check_weights()
        self.lam, self.alpha = _nonneg("lam", lam), _nonneg("alpha", alpha)
        self.params = {"lam": self.lam, "alpha": self.alpha}

    def rule(self) -> E1.TransitionRule:
        return E1.TransitionRule(3, (E1.Induced(0, 1, 1, self.lam), E1.Induced(1, 2, 1, self.alpha),
                                     E1.Induced(1, 2, 2, self.alpha)))

    def initial_state(self, *, spreaders=None, count: int | None = None, fraction: float | None = None,
                      rng: RngLike | None = None) -> np.ndarray:
        """All ignorant except the spreaders (indices/mask, a random ``count`` or ``fraction``)."""
        x = np.zeros(self.n, dtype=np.int64)
        x[seed_mask(self.n, seeds=spreaders, count=count, fraction=fraction, rng=rng)] = 1
        return x

    def _can_absorb(self) -> bool:
        return self.alpha > 0

    def analytic(self, quantity: str, *, y0: float | None = None):
        if quantity == "final_ignorant_fraction":
            if y0 is None or not (0 < y0 <= 1):
                raise ValueError("give y0, the initial spreader fraction, in (0, 1]")
            if self.alpha == 0:
                return 0.0
            rho = self.lam / self.alpha
            x0, c = 1.0 - y0, 1.0 + rho
            if x0 == 0:
                return 0.0
            return float(np.real(-lambertw(-c * x0 * np.exp(-rho - x0), 0) / c))
        raise ValueError(f"unknown analytic quantity {quantity!r}")
