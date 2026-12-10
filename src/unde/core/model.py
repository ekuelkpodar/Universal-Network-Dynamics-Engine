"""The Model base class.

A model has a small required core:

* :meth:`Model.initial_state` builds a state vector;
* :meth:`Model.simulate` runs the dynamic from a state and returns a :class:`Result`.

Anything else is an optional *capability* that a model declares explicitly in
``capabilities`` and implements by overriding the matching method:

* ``Capability.FIT`` -> :meth:`Model.fit` (parameter estimation from data);
* ``Capability.INTERVENE`` -> :meth:`Model.intervene` (seed/immunize/perturb);
* ``Capability.ANALYTIC`` -> :meth:`Model.analytic` (closed-form or mean-field results).

There is deliberately no ``step()`` in the base class: event-driven (Gillespie,
point processes) and analytical models would be forced into an unnatural
interface. Stepped models get stepping from their engine instead.

Concrete models are bound to a workbook row with
:func:`unde.core.binding.implements`, which sets ``record`` and ``engine``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

import numpy as np

from ..registry.records import ModelRecord
from ..substrates.base import Substrate


class Capability(str, Enum):
    FIT = "fit"
    INTERVENE = "intervene"
    ANALYTIC = "analytic"


class CapabilityNotSupported(NotImplementedError):
    pass


@dataclass
class Result:
    """Output of :meth:`Model.simulate`.

    ``final_state`` is always present. ``times`` and the arrays in
    ``trajectory`` (observable name -> values aligned with ``times``) are
    filled by time-resolved simulations. ``states`` optionally holds full
    per-node snapshots aligned with ``times``. ``meta`` records parameters,
    convergence information and engine diagnostics.
    """

    final_state: np.ndarray
    times: np.ndarray | None = None
    trajectory: dict[str, np.ndarray] = field(default_factory=dict)
    states: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.trajectory[key]


class Model(ABC):
    # Set by @implements from the workbook. Never set these by hand.
    record: ClassVar[ModelRecord]
    model_id: ClassVar[str]
    engine: ClassVar[str]

    #: Optional capabilities this model implements.
    capabilities: ClassVar[frozenset[Capability]] = frozenset()
    #: Substrate kinds this implementation accepts. Must be a subset of the
    #: kinds the workbook lists for the model (checked by @implements).
    #: Empty for population-level models (all substrate columns "No" in the
    #: workbook), which take no substrate.
    substrate_kinds: ClassVar[frozenset[str]] = frozenset({"static"})

    def __init__(self, substrate: Substrate | None = None):
        if not self.substrate_kinds:
            if substrate is not None:
                raise TypeError(f"{type(self).__name__} is population-level and takes no substrate")
            self.substrate = None
            return
        if not isinstance(substrate, Substrate):
            raise TypeError(f"substrate must be a Substrate, got {type(substrate).__name__}")
        if substrate.kind not in self.substrate_kinds:
            raise TypeError(
                f"{type(self).__name__} accepts substrates {sorted(self.substrate_kinds)}, "
                f"not {substrate.kind!r}"
            )
        self.substrate = substrate

    @property
    def n(self) -> int:
        """Number of nodes (or streams, for population-level models that override this)."""
        if self.substrate is None:
            raise AttributeError(f"{type(self).__name__} has no substrate")
        return self.substrate.n_nodes

    # ------------------------------------------------------------------ required core
    @abstractmethod
    def initial_state(self, **spec) -> Any:
        """Build an initial state: a node-state array, or an
        :class:`~unde.core.events.EventHistory` for point-process models.
        Stochastic initialisations take ``rng=``."""

    @abstractmethod
    def simulate(self, state0: Any, **run) -> Result:
        """Run the dynamic from ``state0``. Stochastic models require ``rng=``."""

    # ------------------------------------------------------------------ optional
    @classmethod
    def supports(cls, capability: Capability) -> bool:
        return capability in cls.capabilities

    def fit(self, data: Any, **kwargs) -> Any:
        raise CapabilityNotSupported(f"{type(self).__name__} does not support fit")

    def intervene(self, state: np.ndarray, **kwargs) -> np.ndarray:
        raise CapabilityNotSupported(f"{type(self).__name__} does not support intervene")

    def analytic(self, quantity: str, **kwargs) -> Any:
        raise CapabilityNotSupported(f"{type(self).__name__} provides no analytic results")

    def __repr__(self) -> str:
        mid = getattr(self, "model_id", "?")
        where = "population-level" if self.substrate is None else f"on {self.substrate!r}"
        return f"<{type(self).__name__} {mid} {where}>"
