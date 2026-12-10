"""Load and validate the propagation model registry workbook.

The workbook is read with openpyxl in read-only, ``data_only`` mode (cached
formula values) and is never written. Every problem found is collected and
reported together in a single :class:`RegistryError`, so a malformed workbook
fails loudly and completely rather than one row at a time.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import openpyxl

from .records import (
    SUBSTRATE_COLUMNS,
    EngineRecord,
    ModelRecord,
    Randomness,
    RegistryProblem,
    Relation,
    StateType,
    TimeKind,
    _Vocabulary,
)

WORKBOOK_FILENAME = "Propagation model registry.xlsx"
ENV_VAR = "UNDE_REGISTRY_PATH"

_ID_RE = re.compile(r"PM-\d{3}")
_ENGINE_RE = re.compile(r"E\d+")

REGISTRY_COLUMNS = (
    "ID", "Model", "Family", "Engine", "Build wave", "Draft priority rank", "Status",
    "Mechanism", "Draft entry", "Absorbs", "Source", "State type", "Time", "Randomness",
    "Key parameters", *SUBSTRATE_COLUMNS, "Substrate confidence", "Domains",
    "Known library", "Description check", "Priority score",
)
ENGINE_COLUMNS = ("Code", "Engine", "Models", "Build wave", "Method", "Draft engine", "Cost (1-3)")
RELATION_COLUMNS = ("From", "Relation", "To", "Note", "Basis")
FAMILY_COLUMNS = ("Family", "Models")


class RegistryError(ValueError):
    """The workbook is missing, unreadable, or fails validation."""

    def __init__(self, problems: list[RegistryProblem] | str):
        if isinstance(problems, str):
            self.problems: list[RegistryProblem] = []
            super().__init__(problems)
        else:
            self.problems = list(problems)
            lines = "\n  ".join(str(p) for p in self.problems)
            super().__init__(f"{len(self.problems)} problem(s) in registry workbook:\n  {lines}")


# --------------------------------------------------------------------------- paths

def find_workbook(start: Path | None = None) -> Path:
    """Locate the workbook.

    Order: the ``UNDE_REGISTRY_PATH`` environment variable; then the directory of
    ``start`` (default: this file) and each parent; then the current directory
    and each parent. Raises :class:`RegistryError` if none is found.
    """
    env = os.environ.get(ENV_VAR)
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise RegistryError(f"{ENV_VAR}={env!r} does not point to a file")
        return p
    roots = [Path(start or __file__).resolve(), Path.cwd().resolve()]
    for root in roots:
        for d in [root, *root.parents]:
            candidate = d / WORKBOOK_FILENAME
            if candidate.is_file():
                return candidate
    raise RegistryError(
        f"Could not find {WORKBOOK_FILENAME!r}; set {ENV_VAR} to its path."
    )


# --------------------------------------------------------------------------- reading

def _rows(ws, required: tuple[str, ...], sheet: str) -> Iterator[tuple[int, dict[str, Any]]]:
    it = ws.iter_rows(values_only=True)
    try:
        header = next(it)
    except StopIteration:
        raise RegistryError(f"Sheet {sheet!r} is empty") from None
    header = [h.strip() if isinstance(h, str) else h for h in header]
    missing = [c for c in required if c not in header]
    if missing:
        raise RegistryError(f"Sheet {sheet!r} is missing columns {missing}; found {header}")
    for r, values in enumerate(it, start=2):
        if values is None or all(v is None or (isinstance(v, str) and not v.strip()) for v in values):
            continue
        yield r, {h: v for h, v in zip(header, values) if h is not None}


def _text(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _int(v: Any) -> int | None:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, bool):
        raise ValueError(f"expected an integer, got {v!r}")
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f"expected an integer, got {v!r}")
        return int(v)
    return int(str(v).strip())


def _split(v: Any) -> tuple[str, ...]:
    s = _text(v)
    return tuple(x.strip() for x in s.split(",") if x.strip()) if s else ()


class _Collector:
    def __init__(self) -> None:
        self.problems: list[RegistryProblem] = []

    def add(self, sheet: str, row: int, msg: str) -> None:
        self.problems.append(RegistryProblem(sheet, row, msg))


def _load_vocabulary(wb, c: _Collector) -> _Vocabulary:
    voc = _Vocabulary()
    for r, row in _rows(wb["Engines"], ENGINE_COLUMNS, "Engines"):
        try:
            code = _text(row["Code"])
            if not code or not _ENGINE_RE.fullmatch(code):
                raise ValueError(f"bad engine code {row['Code']!r}")
            if code in voc.engines:
                raise ValueError(f"duplicate engine code {code}")
            wave = _int(row["Build wave"])
            if wave is None:
                raise ValueError("missing Build wave")
            voc.engines[code] = EngineRecord(
                code=code,
                name=_text(row["Engine"]) or "",
                build_wave=wave,
                method=_text(row["Method"]) or "",
                draft_engine=_text(row["Draft engine"]) or "",
                cost=_int(row["Cost (1-3)"]) or 0,
                model_count=_int(row["Models"]),
            )
        except (ValueError, TypeError) as e:
            c.add("Engines", r, str(e))
    for r, row in _rows(wb["Families"], FAMILY_COLUMNS, "Families"):
        name = _text(row["Family"])
        if not name:
            c.add("Families", r, "missing Family")
            continue
        try:
            voc.families[name] = _int(row["Models"]) or 0
        except ValueError as e:
            c.add("Families", r, str(e))
    statuses = []
    for row in wb["Dropdown options"].iter_rows(values_only=True):
        if row and _text(row[0]):
            statuses.append(_text(row[0]))
    voc.statuses = tuple(statuses)
    if not voc.statuses:
        c.add("Dropdown options", 1, "no status values found")
    return voc


def _parse_model(r: int, row: dict[str, Any], voc: _Vocabulary, c: _Collector) -> ModelRecord | None:
    errs: list[str] = []

    def req(col: str) -> str:
        v = _text(row.get(col))
        if v is None:
            errs.append(f"missing {col}")
            return ""
        return v

    def enum(col: str, cls):
        v = req(col)
        try:
            return cls(v)
        except ValueError:
            if v:
                errs.append(f"{col}={v!r} not one of {[e.value for e in cls]}")
            return None

    mid = req("ID")
    if mid and not _ID_RE.fullmatch(mid):
        errs.append(f"ID {mid!r} does not match PM-NNN")
    engine = req("Engine")
    if engine and engine not in voc.engines:
        errs.append(f"Engine {engine!r} not in Engines tab")
    family = req("Family")
    if family and family not in voc.families:
        errs.append(f"Family {family!r} not in Families tab")
    status = req("Status")
    if status and status not in voc.statuses:
        errs.append(f"Status {status!r} not in {list(voc.statuses)}")
    try:
        wave = _int(row.get("Build wave"))
        if wave is None:
            errs.append("missing Build wave")
        elif engine in voc.engines and voc.engines[engine].build_wave != wave:
            errs.append(f"Build wave {wave} != wave {voc.engines[engine].build_wave} of engine {engine}")
    except ValueError as e:
        errs.append(f"Build wave: {e}")
        wave = None
    try:
        rank = _int(row.get("Draft priority rank"))
    except ValueError as e:
        errs.append(f"Draft priority rank: {e}")
        rank = None
    try:
        score = _int(row.get("Priority score"))
        if score is None:
            errs.append("missing Priority score")
    except ValueError as e:
        errs.append(f"Priority score: {e}")
        score = None
    substrates = set()
    for col, kind in SUBSTRATE_COLUMNS.items():
        v = _text(row.get(col))
        if v == "Yes":
            substrates.add(kind)
        elif v != "No":
            errs.append(f"{col}={v!r} must be Yes or No")
    absorbs = _split(row.get("Absorbs"))
    for a in absorbs:
        if not re.fullmatch(r"#\d+", a):
            errs.append(f"Absorbs entry {a!r} is not of the form #N")

    state_type = enum("State type", StateType)
    time = enum("Time", TimeKind)
    randomness = enum("Randomness", Randomness)
    mechanism = req("Mechanism")
    key_params = req("Key parameters")
    model = req("Model")
    draft_entry = req("Draft entry")
    confidence = req("Substrate confidence")
    domains = _split(row.get("Domains"))
    if not domains:
        errs.append("missing Domains")
    check = req("Description check")

    if errs:
        for e in errs:
            c.add("Registry", r, f"{mid or '?'}: {e}")
        return None
    return ModelRecord(
        id=mid, model=model, family=family, engine=engine, build_wave=wave,
        draft_priority_rank=rank, status=status, mechanism=mechanism,
        draft_entry=draft_entry, absorbs=absorbs, source=_text(row.get("Source")),
        state_type=state_type, time=time, randomness=randomness,
        key_parameters=key_params, substrates=frozenset(substrates),
        substrate_confidence=confidence, domains=domains,
        known_library=_split(row.get("Known library")), description_check=check,
        priority_score=score,
    )


def load_registry(path: str | os.PathLike | None = None):
    """Read and validate the workbook, returning a :class:`~unde.registry.Registry`.

    Raises :class:`RegistryError` listing every problem if any row is malformed.
    """
    from .registry import Registry  # local import to avoid a cycle

    p = Path(path) if path is not None else find_workbook()
    if not p.is_file():
        raise RegistryError(f"Workbook not found: {p}")
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    try:
        for sheet in ("Registry", "Engines", "Families", "Relations", "Dropdown options"):
            if sheet not in wb.sheetnames:
                raise RegistryError(f"Workbook {p} has no {sheet!r} sheet")
        c = _Collector()
        voc = _load_vocabulary(wb, c)

        models: dict[str, ModelRecord] = {}
        seen_ids: set[str] = set()  # includes malformed rows, so errors do not cascade
        for r, row in _rows(wb["Registry"], REGISTRY_COLUMNS, "Registry"):
            if (rid := _text(row.get("ID"))):
                seen_ids.add(rid)
            rec = _parse_model(r, row, voc, c)
            if rec is None:
                continue
            if rec.id in models:
                c.add("Registry", r, f"duplicate ID {rec.id}")
                continue
            models[rec.id] = rec

        relations: list[Relation] = []
        for r, row in _rows(wb["Relations"], RELATION_COLUMNS, "Relations"):
            src, rel, dst = (_text(row[k]) for k in ("From", "Relation", "To"))
            bad = [k for k, v in (("From", src), ("Relation", rel), ("To", dst)) if not v]
            if bad:
                c.add("Relations", r, f"missing {bad}")
                continue
            for x in (src, dst):
                if x not in seen_ids:
                    c.add("Relations", r, f"unknown model ID {x!r}")
            relations.append(Relation(src, rel, dst, _text(row["Note"]) or "", _text(row["Basis"]) or ""))
    finally:
        wb.close()

    # Derived counts in Engines/Families are cached formulas or hand-entered;
    # cross-check them against the Registry rather than trusting them.
    if not c.problems:
        for code, eng in voc.engines.items():
            n = sum(m.engine == code for m in models.values())
            if eng.model_count is not None and eng.model_count != n:
                c.add("Engines", 0, f"{code}: Models={eng.model_count} but Registry has {n}")
        for fam, count in voc.families.items():
            n = sum(m.family == fam for m in models.values())
            if count != n:
                c.add("Families", 0, f"{fam}: Models={count} but Registry has {n}")
    if c.problems:
        raise RegistryError(c.problems)
    return Registry(models=models, engines=voc.engines, families=voc.families,
                    statuses=voc.statuses, relations=tuple(relations), path=p)


@lru_cache(maxsize=1)
def _cached_default(path_str: str):
    return load_registry(path_str)


def default_registry():
    """The registry loaded from :func:`find_workbook`, cached per path."""
    return _cached_default(str(find_workbook()))
