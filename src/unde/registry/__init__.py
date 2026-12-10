"""Registry loader: the workbook as typed records."""

from .loader import (
    ENV_VAR,
    WORKBOOK_FILENAME,
    RegistryError,
    default_registry,
    find_workbook,
    load_registry,
)
from .records import (
    EngineRecord,
    ModelRecord,
    Randomness,
    Relation,
    StateType,
    TimeKind,
)
from .registry import Registry


def get(model_id: str) -> ModelRecord:
    """Shortcut for ``default_registry().get(model_id)``."""
    return default_registry().get(model_id)


__all__ = [
    "ENV_VAR", "WORKBOOK_FILENAME", "EngineRecord", "ModelRecord", "Randomness",
    "Registry", "RegistryError", "Relation", "StateType", "TimeKind",
    "default_registry", "find_workbook", "get", "load_registry",
]
