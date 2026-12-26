"""Symbolic and data-only checks for forward-call binding."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry


pytestmark = pytest.mark.cpu_safe


class ParameterScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(3))

    def forward(self, x):
        return x.mul(self.gamma.reshape(1, -1, 1, 1))


def test_constant_parameter_shape_becomes_channel_scale():
    trace = trace_calls(ParameterScale(), default_registry())
    calls = bind_calls(trace)
    assert len(calls) == 1
    assert calls[0].args[1] == (1, 3, 1, 1)
    assert calls[0].input_ids == (trace.image,)


class InvalidReshape(nn.Module):
    def forward(self, x):
        return x.reshape(1, -1)


def test_spatial_reshape_is_rejected():
    with pytest.raises(ValueError, match="spatial grid"):
        bind_calls(trace_calls(InvalidReshape(), default_registry()))


class KeywordNorm(nn.Module):
    def forward(self, x):
        return F.layer_norm(input=x, normalized_shape=(3,))


def test_keyword_norm_shape_is_call_local():
    trace = trace_calls(KeywordNorm(), default_registry())
    calls = bind_calls(trace)
    assert calls[0].configuration == (3,)
    assert calls[0].input_ids == (trace.image,)


class Repeated(nn.Module):
    def forward(self, x):
        return x * x


def test_repeated_spatial_operand_is_deduplicated():
    trace = trace_calls(Repeated(), default_registry())
    calls = bind_calls(trace)
    assert calls[0].input_ids == (trace.image,)
    assert calls[0].args[0] == calls[0].args[1]
