"""In-memory view of the validated registry."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

from .records import EngineRecord, ModelRecord, Relation


def _as_set(v) -> set | None:
    if v is None:
        return None
    if isinstance(v, (str, int)):
        return {v}
    return set(v)


@dataclass(frozen=True)
class Registry:
    models: dict[str, ModelRecord]
    engines: dict[str, EngineRecord]
    families: dict[str, int]
    statuses: tuple[str, ...]
    relations: tuple[Relation, ...]
    path: Path

    # ------------------------------------------------------------------ lookup
    def get(self, model_id: str) -> ModelRecord:
        try:
            return self.models[model_id]
        except KeyError:
            raise KeyError(f"{model_id!r} is not in the registry ({self.path.name})") from None

    def engine(self, code: str) -> EngineRecord:
        try:
            return self.engines[code]
        except KeyError:
            raise KeyError(f"engine {code!r} is not in the Engines tab") from None

    def __contains__(self, model_id: object) -> bool:
        return model_id in self.models

    def __iter__(self) -> Iterator[ModelRecord]:
        return iter(self.models.values())

    def __len__(self) -> int:
        return len(self.models)

    # ------------------------------------------------------------------ filters
    def filter(
        self,
        *,
        engine: str | Iterable[str] | None = None,
        family: str | Iterable[str] | None = None,
        wave: int | Iterable[int] | None = None,
        status: str | Iterable[str] | None = None,
        substrate: str | None = None,
    ) -> list[ModelRecord]:
        """Models matching every given criterion, in registry order.

        ``family`` accepts the full family name or its letter code (``"A"``).
        Unknown filter values raise ``ValueError`` instead of silently matching nothing.
        """
        engines, families, waves, statuses = map(_as_set, (engine, family, wave, status))
        if engines and (bad := engines - self.engines.keys()):
            raise ValueError(f"unknown engine(s) {sorted(bad)}")
        if families:
            codes = {f.split(" ", 1)[0]: f for f in self.families}
            resolved = set()
            for f in families:
                if f in self.families:
                    resolved.add(f)
                elif f in codes:
                    resolved.add(codes[f])
                else:
                    raise ValueError(f"unknown family {f!r}")
            families = resolved
        if waves and (bad := waves - {e.build_wave for e in self.engines.values()}):
            raise ValueError(f"unknown build wave(s) {sorted(bad)}")
        if statuses and (bad := statuses - set(self.statuses)):
            raise ValueError(f"unknown status(es) {sorted(bad)}")
        out = []
        for m in self.models.values():
            if engines and m.engine not in engines:
                continue
            if families and m.family not in families:
                continue
            if waves and m.build_wave not in waves:
                continue
            if statuses and m.status not in statuses:
                continue
            if substrate and not m.supports_substrate(substrate):
                continue
            out.append(m)
        return out

    # ------------------------------------------------------------------ relations
    def relations_graph(self) -> nx.MultiDiGraph:
        """The Relations tab as a directed multigraph over model IDs.

        Nodes carry ``model`` and ``engine`` attributes; edges carry
        ``relation``, ``note`` and ``basis``.
        """
        g = nx.MultiDiGraph()
        for rel in self.relations:
            for x in (rel.source, rel.target):
                if x not in g:
                    rec = self.models[x]
                    g.add_node(x, model=rec.model, engine=rec.engine)
            g.add_edge(rel.source, rel.target, relation=rel.relation, note=rel.note, basis=rel.basis)
        return g

    def relations_of(self, model_id: str) -> list[Relation]:
        self.get(model_id)
        return [r for r in self.relations if model_id in (r.source, r.target)]
