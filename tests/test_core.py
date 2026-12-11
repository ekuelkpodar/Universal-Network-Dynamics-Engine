import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from unde.core import (
    Capability, CapabilityNotSupported, Model, ModelBindingError, Result,
    as_generator, implements, spawn,
)
from unde.substrates import StaticGraph, Substrate


# ----------------------------------------------------------------- substrate
def test_from_networkx_undirected_weighted():
    G = nx.Graph()
    G.add_edge("a", "b", weight=2.0)
    G.add_edge("b", "c")
    S = StaticGraph.from_networkx(G)
    assert not S.directed and S.n_nodes == 3 and S.n_edges == 4
    a, b, c = (S.index[x] for x in "abc")
    A = S.adjacency().toarray()
    assert A[a, b] == A[b, a] == 2.0 and A[b, c] == 1.0
    tgt, w = S.out_neighbors(b)
    assert dict(zip(tgt.tolist(), w.tolist())) == {a: 2.0, c: 1.0}
    np.testing.assert_array_equal(S.out_degree(), S.in_degree())


def test_directed_in_out():
    G = nx.DiGraph([(0, 1), (0, 2), (2, 1)])
    S = StaticGraph.from_networkx(G, weight=None)
    assert S.directed
    np.testing.assert_array_equal(S.out_degree(), [2, 0, 1])
    np.testing.assert_array_equal(S.in_degree(), [0, 2, 1])
    src, _ = S.in_neighbors(1)
    assert sorted(src.tolist()) == [0, 2]
    assert set(S.to_networkx().edges()) == set(G.edges())


def test_from_scipy_infers_direction_and_validates():
    A = sparse.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    assert not StaticGraph.from_scipy(A).directed
    assert StaticGraph.from_scipy(np.array([[0, 1.0], [0, 0]])).directed
    with pytest.raises(ValueError, match="not symmetric"):
        StaticGraph(np.array([[0, 1.0], [0, 0]]), directed=False)
    with pytest.raises(ValueError, match="square"):
        StaticGraph(np.ones((2, 3)), directed=True)
    with pytest.raises(ValueError, match="non-finite"):
        StaticGraph(np.array([[0, np.inf], [np.inf, 0]]), directed=False)


def test_from_edges_undirected_symmetric():
    S = StaticGraph.from_edges(3, [(0, 1), (1, 2)], directed=False)
    A = S.adjacency().toarray()
    np.testing.assert_array_equal(A, A.T)
    assert A.sum() == 4


def test_substrate_is_abstract():
    with pytest.raises(TypeError):
        Substrate()


# ----------------------------------------------------------------- rng
def test_rng_reproducible_and_strict():
    assert as_generator(5).random() == as_generator(5).random()
    g = np.random.default_rng(1)
    assert as_generator(g) is g
    with pytest.raises(TypeError, match="rng is required"):
        as_generator(None)
    with pytest.raises(TypeError):
        as_generator(1.5)
    a, b = spawn(3, 2)
    assert a.random() != b.random()
    assert [x.random() for x in spawn(3, 2)] == [x.random() for x in spawn(3, 2)]


# ----------------------------------------------------------------- model + binding
class _Toy(Model):
    def initial_state(self, **spec):
        return np.zeros(self.n)

    def simulate(self, state0, **run):
        return Result(final_state=state0)


def test_binding_sets_record(registry):
    @implements("PM-031", engine="E3", registry=registry)
    class Toy(_Toy):
        pass
    assert Toy.record.model == "Graph Laplacian diffusion"
    assert Toy.model_id == "PM-031" and Toy.engine == "E3"
    m = Toy(StaticGraph.from_edges(2, [(0, 1)], directed=False))
    assert m.simulate(m.initial_state()).final_state.shape == (2,)


def test_binding_rejects_unknown_id(registry):
    with pytest.raises(ModelBindingError, match="not in the registry"):
        implements("PM-999", engine="E1", registry=registry)(type("X", (_Toy,), {}))


def test_binding_rejects_wrong_engine(registry):
    with pytest.raises(ModelBindingError, match="workbook puts PM-003 .SIR. on E1"):
        implements("PM-003", engine="E3", registry=registry)(type("X", (_Toy,), {}))


def test_binding_rejects_non_model(registry):
    with pytest.raises(ModelBindingError):
        implements("PM-003", engine="E1", registry=registry)(type("X", (), {}))


def test_binding_checks_capabilities(registry):
    undeclared = type("X", (_Toy,), {"capabilities": frozenset({Capability.FIT})})
    with pytest.raises(ModelBindingError, match="does not override fit"):
        implements("PM-003", engine="E1", registry=registry)(undeclared)
    hidden = type("Y", (_Toy,), {"analytic": lambda self, q: 1})
    with pytest.raises(ModelBindingError, match="does not declare 'analytic'"):
        implements("PM-003", engine="E1", registry=registry)(hidden)


def test_binding_checks_substrate_kinds(registry):
    # PM-020 Watts: workbook says Temporal = No
    cls = type("X", (_Toy,), {"substrate_kinds": frozenset({"static", "temporal"})})
    with pytest.raises(ModelBindingError, match="temporal"):
        implements("PM-020", engine="E2", registry=registry)(cls)


def test_undeclared_capability_raises_at_call(registry):
    Toy = implements("PM-031", engine="E3", registry=registry)(type("T", (_Toy,), {}))
    m = Toy(StaticGraph.from_edges(2, [(0, 1)], directed=False))
    assert not Toy.supports(Capability.FIT)
    with pytest.raises(CapabilityNotSupported):
        m.fit(None)


def test_model_rejects_wrong_substrate_kind(registry):
    class Fake(StaticGraph):
        kind = "temporal"
    Toy = implements("PM-031", engine="E3", registry=registry)(type("T", (_Toy,), {}))
    with pytest.raises(TypeError, match="temporal"):
        Toy(Fake(np.zeros((2, 2)), directed=False))


def test_global_registry_rejects_second_implementation():
    from unde.core import implementation
    assert implementation("PM-003").__name__ == "SIR"
    with pytest.raises(ModelBindingError, match="already implemented"):
        implements("PM-003", engine="E1")(type("OtherSIR", (_Toy,), {}))
    with pytest.raises(KeyError, match="no implementation"):
        implementation("PM-007")  # Daley-Kendall: not implemented
