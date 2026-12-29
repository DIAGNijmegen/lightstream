"""Symbolic public reducer payload projection; no model evaluation."""

from dataclasses import replace
import operator
from types import SimpleNamespace

import pytest
from torch import nn
from torch.fx import Graph, GraphModule

from lightstream.core.analytical_geometry.tracer import ResolvedTrace, TraceCall
from lightstream.core.engine.preparation import InstallationTransaction
from lightstream.core.reducers.adapter import ReducerAdapter
from lightstream.core.reducers.base import AdditiveReducer


pytestmark = pytest.mark.cpu_safe


class FixtureReducer(AdditiveReducer):
    def compute_tile_statistics(self, *inputs, valid_mask=None):
        raise AssertionError("no execution")

    def compute_image_result(self, *statistics):
        raise AssertionError("no execution")


def fixture():
    model = nn.Module()
    model.first_registered = FixtureReducer()
    model.second_registered = FixtureReducer()
    graph = Graph()
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    merge = graph.call_function(operator.add, (a, b))
    graph.call_function(operator.add, (a, b))
    first = graph.call_module("first_registered", (b,))
    second = graph.call_module("second_registered", (a, b, a))
    graph.output({"nested": (second, merge, first)})
    gm = GraphModule(model, graph)
    reducer = SimpleNamespace(streaming_layer=ReducerAdapter)
    native = SimpleNamespace(streaming_layer=None)
    calls = (TraceCall(merge.name, operator.add, "call_function", (), (), native),
             TraceCall("add_1", operator.add, "call_function", (), (), native),
             TraceCall(first.name, "first_registered", "call_module", (), (), reducer),
             TraceCall(second.name, "second_registered", "call_module", (), (), reducer))
    resolved = ResolvedTrace(gm, calls, "a", None,
                             ("a", "b", "a", merge.name, "b"),
                             ("nested[0][0]", "nested[0][1]", "nested[0][2]", "nested[1]", "nested[2]"),
                             (), ((0, 1, 2), (3,), (4,)))
    return model, resolved, {first.name: object(), second.name: object()}


def test_nested_reducer_groups_preserve_order_and_reinstall():
    model, trace, bindings = fixture()
    first, second = model.first_registered, model.second_registered
    transaction = InstallationTransaction(model, trace, bindings)
    assert tuple(call.call_id for call in trace.calls[:2]) == ("add", "add_1")
    assert all(call.registration.streaming_layer is None for call in trace.calls[:2])
    for _ in range(2):
        transaction.install()
        records = transaction.bindings_for_outputs()
        assert [record[0] for record in records] == ["nested[0]", "nested[1]", "nested[2]"]
        assert records[0][1] is model.second_registered
        assert records[0][2] == ("a", "b", "a")
        assert records[0][3] == ("nested[0][0]", "nested[0][1]", "nested[0][2]")
        assert records[1][1] is None and records[1][2] == ("add",)
        assert records[2][1] is model.first_registered and records[2][2] == ("b",)
        assert sum(record[1] is model.first_registered for record in records) == 1
        assert sum(record[1] is model.second_registered for record in records) == 1
        transaction.restore()
        assert model.first_registered is first and model.second_registered is second


@pytest.mark.parametrize("change", [
    {"head_groups": ((0, 1, 2), (3,), (3,))},
    {"heads": ("b", "b", "a", "add", "b")},
    {"paths": ("bad", "nested[0][1]", "nested[0][2]", "nested[1]", "nested[2]")},
])
def test_broken_projection_is_rejected(change):
    model, trace, bindings = fixture()
    transaction = InstallationTransaction(model, replace(trace, **change), bindings)
    transaction.install()
    with pytest.raises(ValueError, match="trace"):
        transaction.bindings_for_outputs()
    transaction.restore()
