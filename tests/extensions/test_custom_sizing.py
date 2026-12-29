"""External provider sizing survives analytical cache rebinding."""

from dataclasses import replace

import pytest
from torch import nn

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache import encode_analytical_cache, decode_analytical_cache
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.requirements import derive_requirements
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry
from lightstream.core.geometry import Lost

pytestmark = pytest.mark.cpu_safe


class External(nn.Module):
    def forward(self, image):
        raise AssertionError("opaque module must not execute")


class ExtraBorder(GeometryOperator):
    version = 1

    def __init__(self):
        self.forbid_output_size = False

    def tile_rule(self, call):
        return TileRule.border(after=(1, 2))

    def cache_fingerprint(self):
        return ("extra-border", self.version)

    def forward(self, context):
        source = context.resolve(context.args[0]).grid
        lost = source.lost
        return ForwardGeometry(replace(source, height=source.height + 1,
                                       width=source.width + 2,
                                       lost=Lost(lost.top, lost.left,
                                                 lost.bottom + 1, lost.right + 2)), (1, 2))

    def backward(self, context, forward, output_lost):
        return BackwardGeometry((OperandDependency(context.operands[0].binding_id,
            Lost(output_lost.top, output_lost.left,
                 max(0, output_lost.bottom - 1), max(0, output_lost.right - 2))),))

    def output_size(self, input_sizes, metadata):
        if self.forbid_output_size:
            raise AssertionError("stale provider was reused")
        height, width = input_sizes[0]
        return height + metadata[0], width + metadata[1]


def test_external_size_rule_round_trips_and_rebinds():
    def trace(provider):
        registry = default_registry()
        registry.register_module(External, geometry=provider, leaf=True)
        return trace_calls(External(), registry)

    def config(call):
        return ()

    original = ExtraBorder()
    first = trace(original)
    calls = bind_calls(first)
    requirements = derive_requirements(
        calls, first.image, first.heads, first.paths, first.head_groups,
    )
    # The extra row and two columns are entirely invalid. A single input
    # position in each direction still yields one usable result.
    assert requirements.minimum_tile_size == (1, 1)
    assert requirements.required_input_alignment == (1, 1)
    cache = encode_analytical_cache(first, calls, (4, 5), 3, config)
    original.forbid_output_size = True
    second = trace(ExtraBorder())
    bound = decode_analytical_cache(cache, second, bind_calls(second), (4, 5), 3, config)
    assert bound.geometry.safe_step == (4, 5)
    assert bound.geometry.output_grids[0].lost == Lost(0, 0, 1, 2)
    assert bound.output_sizes((7, 11)) == ((8, 13),)
    assert bound.output_sizes((13, 5)) == ((14, 7),)

    revised = ExtraBorder()
    revised.version += 1
    changed = trace(revised)
    with pytest.raises(ValueError, match="fingerprint"):
        decode_analytical_cache(cache, changed, bind_calls(changed), (4, 5), 3, config)


class ConstrainedBorder(ExtraBorder):
    def __init__(self, minimum=(7, 11), multiple=(4, 6)):
        super().__init__()
        self.minimum, self.multiple = minimum, multiple

    def tile_rule(self, call):
        return super().tile_rule(call).with_input_constraints(self.minimum, self.multiple)

    def cache_fingerprint(self):
        return ("constrained-border", self.version, self.minimum, self.multiple)


def test_constrained_sizing_survives_strict_cache_round_trip():
    registry = default_registry()
    registry.register_module(External, geometry=ConstrainedBorder(), leaf=True)
    trace = trace_calls(External(), registry)
    calls = bind_calls(trace)
    requirements = derive_requirements(calls, trace.image, trace.heads, trace.paths,
                                       trace.head_groups)
    assert requirements.minimum_tile_size == (8, 12)
    assert requirements.minimum_square_tile_size == 12
    encoded = encode_analytical_cache(trace, calls, (12, 12), 3, lambda call: ())
    registry2 = default_registry()
    registry2.register_module(External, geometry=ConstrainedBorder(), leaf=True)
    fresh = trace_calls(External(), registry2)
    rebound = decode_analytical_cache(encoded, fresh, bind_calls(fresh), (12, 12), 3, lambda call: ())
    assert rebound.requirements.tile_multiple == (4, 6)
    assert rebound.output_sizes((7, 11)) == ((8, 13),)
    with pytest.raises(ValueError, match="fingerprint"):
        decode_analytical_cache(encoded, trace, calls, (12, 18), 3, lambda call: ())

    for minimum, multiple in [((8, 11), (4, 6)), ((7, 11), (3, 6))]:
        changed_registry = default_registry()
        changed_registry.register_module(External, geometry=ConstrainedBorder(minimum, multiple), leaf=True)
        changed = trace_calls(External(), changed_registry)
        with pytest.raises(ValueError, match="fingerprint"):
            decode_analytical_cache(encoded, changed, bind_calls(changed), (12, 12), 3, lambda call: ())