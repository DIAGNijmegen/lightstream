"""External provider sizing survives analytical cache rebinding."""

from dataclasses import replace

import pytest
from torch import nn

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache import encode_analytical_cache, decode_analytical_cache
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry
from lightstream.core.geometry import Lost

pytestmark = pytest.mark.cpu_safe


class External(nn.Module):
    def forward(self, image):
        raise AssertionError("opaque module must not execute")


class ExtraBorder(GeometryOperator):
    version = 1

    def cache_fingerprint(self):
        return ("extra-border", 1)

    def forward(self, context):
        source = context.resolve(context.args[0]).grid
        return ForwardGeometry(replace(source, height=source.height + 1,
                                       width=source.width + 2), (1, 2))

    def backward(self, context, forward, output_lost):
        return BackwardGeometry((OperandDependency(context.operands[0].binding_id,
                                                    Lost(0, 0, 0, 0)),))

    def output_size(self, input_sizes, metadata):
        height, width = input_sizes[0]
        return height + metadata[0], width + metadata[1]


def test_external_size_rule_round_trips_and_rebinds():
    def trace():
        registry = default_registry()
        registry.register_module(External, geometry=ExtraBorder(), leaf=True)
        return trace_calls(External(), registry)

    first = trace()
    config = lambda call: ()
    cache = encode_analytical_cache(first, bind_calls(first), (4, 5), 3, config)
    second = trace()
    bound = decode_analytical_cache(cache, second, bind_calls(second), (4, 5), 3, config)
    assert bound.output_sizes((7, 11)) == ((8, 13),)
    assert bound.output_sizes((13, 5)) == ((14, 7),)
