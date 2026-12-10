import hashlib

import networkx as nx
import pytest

from unde.registry import (
    ModelRecord,
    Randomness,
    RegistryError,
    StateType,
    TimeKind,
    load_registry,
)


def _col(ws, name):
    for c in ws[1]:
        if c.value == name:
            return c.column
    raise KeyError(name)


def _row_of(ws, model_id):
    for r in range(2, ws.max_row + 1):
        if ws.cell(r, 1).value == model_id:
            return r
    raise KeyError(model_id)


def test_loads_all_rows(registry):
    assert len(registry) == 233
    assert len(registry.engines) == 13
    assert len(registry.families) == 25


def test_get_returns_typed_record(registry):
    rec = registry.get("PM-003")
    assert isinstance(rec, ModelRecord)
    assert rec.model == "SIR"
    assert rec.engine == "E1"
    assert rec.build_wave == 1
    assert rec.state_type is StateType.MULTI_STATE
    assert rec.time is TimeKind.CONTINUOUS
    assert rec.randomness is Randomness.STOCHASTIC
    assert rec.doi == "10.1098/rspa.1927.0118"
    assert rec.family_code == "A"
    assert rec.supports_substrate("static")
    assert rec.absorbs == ("#21",)


def test_get_unknown_raises(registry):
    with pytest.raises(KeyError, match="PM-999"):
        registry.get("PM-999")


def test_filters(registry):
    wave1 = registry.filter(wave=1)
    assert wave1 and all(m.build_wave == 1 for m in wave1)
    e2 = registry.filter(engine="E2", wave=1)
    assert {"PM-015", "PM-019", "PM-020"} <= {m.id for m in e2}
    assert all(m.engine == "E2" for m in e2)
    # family by letter code and by full name agree
    assert registry.filter(family="A") == registry.filter(family="A Compartmental contagion")
    cands = registry.filter(status="Candidate")
    assert cands and all(m.status == "Candidate" for m in cands)
    # wave of each model equals the wave of its engine (workbook invariant)
    for m in registry:
        assert m.build_wave == registry.engine(m.engine).build_wave
    multi = registry.filter(engine=["E1", "E3"])
    assert {m.engine for m in multi} == {"E1", "E3"}


@pytest.mark.parametrize("kwargs", [{"engine": "E99"}, {"family": "Z"}, {"wave": 9}, {"status": "Done-ish"}])
def test_filter_rejects_unknown_values(registry, kwargs):
    with pytest.raises(ValueError):
        registry.filter(**kwargs)


def test_engine_counts_match_registry(registry):
    for code, eng in registry.engines.items():
        assert eng.model_count == len(registry.filter(engine=code))


def test_relations_graph(registry):
    g = registry.relations_graph()
    assert isinstance(g, nx.MultiDiGraph)
    assert g.number_of_edges() == len(registry.relations) == 35
    rels = {d["relation"] for _, _, d in g.edges("PM-015", data=True)}
    assert "maps to" in rels and g.has_edge("PM-015", "PM-074")
    assert g.has_edge("PM-046", "PM-031")
    assert g.nodes["PM-046"]["model"] == "DeGroot"
    assert {r.target for r in registry.relations_of("PM-018")} == {"PM-015", "PM-019"}


def test_loader_does_not_modify_workbook(workbook_path):
    before = hashlib.sha256(workbook_path.read_bytes()).hexdigest()
    load_registry(workbook_path)
    assert hashlib.sha256(workbook_path.read_bytes()).hexdigest() == before


def test_copy_round_trip_is_valid(workbook_copy):
    reg = load_registry(workbook_copy(lambda wb: None))
    assert len(reg) == 233


def _set(model_id, column, value):
    def edit(wb):
        ws = wb["Registry"]
        ws.cell(_row_of(ws, model_id), _col(ws, column)).value = value
    return edit


@pytest.mark.parametrize(
    "edit, message",
    [
        (_set("PM-003", "Engine", "E42"), "Engine 'E42' not in Engines tab"),
        (_set("PM-003", "Build wave", 3), "Build wave 3 != wave 1"),
        (_set("PM-003", "ID", "PM-3"), "does not match PM-NNN"),
        (_set("PM-003", "ID", "PM-002"), "duplicate ID PM-002"),
        (_set("PM-003", "Temporal", "Maybe"), "must be Yes or No"),
        (_set("PM-003", "State type", "Fuzzy"), "State type='Fuzzy'"),
        (_set("PM-003", "Status", "Finished"), "Status 'Finished'"),
        (_set("PM-003", "Family", "Q Quantum"), "not in Families tab"),
        (_set("PM-003", "Model", None), "missing Model"),
        (_set("PM-003", "Priority score", 1.5), "Priority score"),
    ],
)
def test_malformed_rows_fail_loudly(workbook_copy, edit, message):
    with pytest.raises(RegistryError, match=message) as exc:
        load_registry(workbook_copy(edit))
    assert exc.value.problems


def test_relation_to_unknown_id_fails(workbook_copy):
    def edit(wb):
        wb["Relations"].cell(2, 3).value = "PM-999"
    with pytest.raises(RegistryError, match="unknown model ID 'PM-999'"):
        load_registry(workbook_copy(edit))


def test_missing_column_fails(workbook_copy):
    def edit(wb):
        ws = wb["Registry"]
        ws.cell(1, _col(ws, "Randomness")).value = "Random-ness"
    with pytest.raises(RegistryError, match="missing columns"):
        load_registry(workbook_copy(edit))


def test_stale_engine_count_fails(workbook_copy):
    def edit(wb):
        wb["Engines"].cell(2, 3).value = 999
    with pytest.raises(RegistryError, match="E1: Models=999"):
        load_registry(workbook_copy(edit))


def test_all_problems_reported_together(workbook_copy):
    def edit(wb):
        _set("PM-003", "Engine", "E42")(wb)
        _set("PM-015", "Time", "Sometimes")(wb)
    with pytest.raises(RegistryError) as exc:
        load_registry(workbook_copy(edit))
    assert len(exc.value.problems) == 2


def test_env_var_override(monkeypatch, tmp_path):
    from unde.registry import find_workbook
    monkeypatch.setenv("UNDE_REGISTRY_PATH", str(tmp_path / "nope.xlsx"))
    with pytest.raises(RegistryError, match="does not point to a file"):
        find_workbook()
