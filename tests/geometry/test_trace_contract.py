"""Symbolic FX tracing contracts; no tensor or model forward execution."""

import operator

import pytest
import torch
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.reducers import MeanReducer
from lightstream.core.registry import OperatorRegistry


pytestmark = pytest.mark.cpu_safe


class SymbolicOnly(nn.Module):
    """Reject real tensor execution while allowing symbolic tracing."""

    def forward(self, x, mask=None):
        if not isinstance(x, Proxy):
            raise AssertionError("real model forward is forbidden")
        first = self.activation(x)
        second = self.activation(first)
        merged = second + second
        return {"features": merged, "pooled": self.reducer(merged, mask=mask)}

    def __init__(self):
        super().__init__()
        self.activation = nn.ReLU()
        self.reducer = MeanReducer()
        self.unused = nn.Conv2d(1, 1, 1)


def registry():
    rules = OperatorRegistry()
    rules.register_module(nn.ReLU, geometry=object(), leaf=True)
    rules.register_module(MeanReducer, geometry=object(), leaf=True)
    rules.register_function(operator.add, geometry=object())
    return rules


def test_repeated_calls_and_masked_terminal_reducer_keep_public_groups():
    result = trace_calls(SymbolicOnly(), registry())
    assert [call.target for call in result.calls] == ["activation", "activation", "_operator.add", "reducer"]
    assert result.calls[0].call_id != result.calls[1].call_id
    assert result.calls[2].args == (Operand(result.calls[1].call_id),) * 2
    assert result.heads == (result.calls[2].call_id, result.calls[2].call_id)
    assert result.paths == ("features", "pooled")
    assert result.head_groups == ((0,), (1,))
    assert result.calls[3].kwargs == (("mask", Operand(result.mask)),)
    assert all(call.target != "unused" for call in result.calls)


def keyword_add(input, other):
    return input + other


class KeywordModel(nn.Module):
    def forward(self, x):
        return x.add(other=x)


def test_keyword_operand_and_repeated_reference_are_preserved():
    rules = OperatorRegistry()
    rules.register_method("add", geometry=object())
    result = trace_calls(KeywordModel(), rules)
    call = result.calls[0]
    assert call.args == (Operand(result.image),)
    assert call.kwargs == (("other", Operand(result.image)),)


class Composite(nn.Module):
    def forward(self, x):
        return x.sigmoid() * x


class CompositeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.composite = Composite()

    def forward(self, x):
        return self.composite(x)


def test_registered_composite_expands_to_registered_primitives():
    rules = OperatorRegistry()
    rules.register_module(Composite, geometry=object(), leaf=False)
    rules.register_method("sigmoid", geometry=object())
    rules.register_function(operator.mul, geometry=object())
    result = trace_calls(CompositeModel(), rules)
    assert [call.target for call in result.calls] == ["sigmoid", "_operator.mul"]


def test_unsupported_primitive_names_node_and_remedy():
    with pytest.raises(ValueError, match="register a geometry provider"):
        trace_calls(CompositeModel(), OperatorRegistry())


class Dynamic(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x
        return -x


def test_dynamic_control_flow_has_symbolic_diagnostic():
    with pytest.raises(ValueError, match="data-dependent control flow"):
        trace_calls(Dynamic(), OperatorRegistry())


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(1, 1, 1)

    def forward(self, x):
        return self.layer(self.layer(x))


def test_shared_specialized_module_is_rejected_before_installation():
    rules = OperatorRegistry()
    rules.register_module(nn.Conv2d, geometry=object(), leaf=True, )
    rules.register_streaming_layer(StreamingConv, geometry=object(), leaf=True, replace=True)
    model = Shared()
    with pytest.raises(ValueError, match="Shared spatial module layer"):
        trace_calls(model, rules)
    assert isinstance(model.layer, nn.Conv2d)


class StreamingConv:
    reference_type = nn.Conv2d


class IntermediateReducer(nn.Module):
    def __init__(self):
        super().__init__()
        self.reducer = MeanReducer()

    def forward(self, x):
        return self.reducer(x).sigmoid()


def test_nonterminal_reducer_is_rejected():
    rules = registry()
    rules.register_method("sigmoid", geometry=object())
    with pytest.raises(ValueError, match="terminal outputs"):
        trace_calls(IntermediateReducer(), rules)


class MultiPayload(nn.Module):
    def __init__(self):
        super().__init__()
        self.reducer = MeanReducer()

    def forward(self, x, mask=None):
        return [x, {"pool": self.reducer(x, x, mask=mask)}]


def test_nested_output_reducer_group_preserves_payload_occurrences():
    result = trace_calls(MultiPayload(), registry())
    assert result.heads == (result.image, result.image, result.image)
    assert result.paths == ("[0]", "[1].pool[0]", "[1].pool[1]")
    assert result.head_groups == ((0,), (1, 2))


class MisusedMask(nn.Module):
    def forward(self, x, mask=None):
        return x + mask


def test_mask_cannot_be_used_as_spatial_input():
    with pytest.raises(ValueError, match="mask is only supported"):
        trace_calls(MisusedMask(), registry())


class KeywordInput(nn.Module):
    def forward(self, x):
        return torch.sigmoid(input=x)


def test_keyword_only_spatial_input_remains_bound():
    rules = OperatorRegistry()
    rules.register_function(torch.sigmoid, geometry=object())
    result = trace_calls(KeywordInput(), rules)
    assert result.calls[0].args == ()
    assert result.calls[0].kwargs == (("input", Operand(result.image)),)


class SharedReducer(nn.Module):
    def __init__(self):
        super().__init__()
        self.reducer = MeanReducer()

    def forward(self, x):
        return self.reducer(x), self.reducer(x)


def test_shared_reducer_instance_cannot_own_two_outputs():
    with pytest.raises(ValueError, match="one public output"):
        trace_calls(SharedReducer(), registry())
