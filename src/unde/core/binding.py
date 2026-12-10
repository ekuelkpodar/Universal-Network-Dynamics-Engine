"""Bind model implementations to workbook rows.

``@implements("PM-003", engine="E1")`` runs at import time and fails if the ID
is not in the workbook, if the engine disagrees with the workbook, if a
declared capability is not actually implemented, or if the implementation
claims a substrate kind the workbook does not list for that model.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from ..registry import Registry, default_registry
from .model import Capability, Model

M = TypeVar("M", bound=type[Model])

_CAPABILITY_METHODS = {
    Capability.FIT: "fit",
    Capability.INTERVENE: "intervene",
    Capability.ANALYTIC: "analytic",
}

_IMPLEMENTATIONS: dict[str, type[Model]] = {}


class ModelBindingError(TypeError):
    pass


def implements(model_id: str, *, engine: str, registry: Registry | None = None) -> Callable[[M], M]:
    def deco(cls: M) -> M:
        reg = registry if registry is not None else default_registry()
        where = f"{cls.__module__}.{cls.__qualname__}"
        if not (isinstance(cls, type) and issubclass(cls, Model)):
            raise ModelBindingError(f"{where}: @implements needs a Model subclass")
        if model_id not in reg:
            raise ModelBindingError(f"{where}: {model_id} is not in the registry workbook")
        rec = reg.get(model_id)
        if rec.engine != engine:
            raise ModelBindingError(
                f"{where}: declared engine {engine} but the workbook puts {model_id} "
                f"({rec.model}) on {rec.engine}"
            )
        for cap in cls.capabilities:
            name = _CAPABILITY_METHODS[cap]
            if getattr(cls, name) is getattr(Model, name):
                raise ModelBindingError(f"{where}: declares {cap.value!r} but does not override {name}()")
        for cap, name in _CAPABILITY_METHODS.items():
            if cap not in cls.capabilities and getattr(cls, name) is not getattr(Model, name):
                raise ModelBindingError(f"{where}: overrides {name}() but does not declare {cap.value!r}")
        extra = set(cls.substrate_kinds) - rec.substrates
        if extra:
            raise ModelBindingError(
                f"{where}: accepts substrate kinds {sorted(extra)} that the workbook does not list for {model_id}"
            )
        if registry is None:  # an explicit registry (tests, tools) binds without registering globally
            prev = _IMPLEMENTATIONS.get(model_id)
            if prev is not None and (prev.__module__, prev.__qualname__) != (cls.__module__, cls.__qualname__):
                raise ModelBindingError(
                    f"{where}: {model_id} is already implemented by {prev.__module__}.{prev.__qualname__}"
                )
            _IMPLEMENTATIONS[model_id] = cls
        cls.record = rec
        cls.model_id = model_id
        cls.engine = engine
        return cls

    return deco


def implementation(model_id: str) -> type[Model]:
    """The class implementing ``model_id`` (imports :mod:`unde.models` first)."""
    import unde.models  # noqa: F401  (registers the built-in models)

    try:
        return _IMPLEMENTATIONS[model_id]
    except KeyError:
        raise KeyError(f"{model_id} has no implementation yet") from None


def implemented_ids() -> list[str]:
    import unde.models  # noqa: F401

    return sorted(_IMPLEMENTATIONS)
