"""Typed records for the rows of the propagation model registry workbook.

The vocabularies for State type, Time and Randomness are a schema the code
reasons about, so they are enums here. Everything else that the workbook
enumerates itself (engines, families, statuses) is validated against the
workbook's own tabs at load time, not hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class StateType(str, Enum):
    BINARY = "Binary"
    MULTI_STATE = "Multi-state"
    CONTINUOUS = "Continuous"
    COUNT = "Count"
    EVENT = "Event"
    POSITION = "Position"
    MIXED = "Mixed"


class TimeKind(str, Enum):
    DISCRETE = "Discrete"
    CONTINUOUS = "Continuous"
    STATIC = "Static"
    EVENT_DRIVEN = "Event-driven"


class Randomness(str, Enum):
    STOCHASTIC = "Stochastic"
    DETERMINISTIC = "Deterministic"
    EITHER = "Either"


#: Substrate column header in the workbook -> substrate kind used in code.
SUBSTRATE_COLUMNS: dict[str, str] = {
    "Static graph": "static",
    "Temporal": "temporal",
    "Multilayer": "multilayer",
    "Higher-order": "higher_order",
    "Adaptive": "adaptive",
}


@dataclass(frozen=True, slots=True)
class EngineRecord:
    """One row of the Engines tab."""

    code: str
    name: str
    build_wave: int
    method: str
    draft_engine: str
    cost: int
    #: Cached value of the Models formula; None if the file has no cached value.
    model_count: int | None


@dataclass(frozen=True, slots=True)
class ModelRecord:
    """One row of the Registry tab."""

    id: str
    model: str
    family: str
    engine: str
    build_wave: int
    draft_priority_rank: int | None
    status: str
    mechanism: str
    draft_entry: str
    absorbs: tuple[str, ...]
    source: str | None
    state_type: StateType
    time: TimeKind
    randomness: Randomness
    key_parameters: str
    substrates: frozenset[str]
    substrate_confidence: str
    domains: tuple[str, ...]
    known_library: tuple[str, ...]
    description_check: str
    priority_score: int

    @property
    def family_code(self) -> str:
        """The single-letter family code, e.g. ``"A"`` for "A Compartmental contagion"."""
        return self.family.split(" ", 1)[0]

    @property
    def doi(self) -> str | None:
        """The bare DOI if Source is a doi.org URL, else None."""
        if self.source and self.source.startswith("https://doi.org/"):
            return self.source[len("https://doi.org/"):]
        return None

    def supports_substrate(self, kind: str) -> bool:
        return kind in self.substrates


@dataclass(frozen=True, slots=True)
class Relation:
    """One row of the Relations tab: ``source --relation--> target``."""

    source: str
    relation: str
    target: str
    note: str
    basis: str


@dataclass(frozen=True, slots=True)
class RegistryProblem:
    """A validation problem found while loading the workbook."""

    sheet: str
    row: int
    message: str

    def __str__(self) -> str:
        return f"{self.sheet}!row {self.row}: {self.message}"


@dataclass(slots=True)
class _Vocabulary:
    engines: dict[str, EngineRecord] = field(default_factory=dict)
    families: dict[str, int] = field(default_factory=dict)
    statuses: tuple[str, ...] = ()
