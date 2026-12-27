"""Check external declarations on bound calls using metadata alone."""

import pytest
from torch import nn

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.errors import InvalidTileError, UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import GeometryOperator
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.requirements import derive_requirements
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry


pytestmark = pytest.mark.cpu_safe


class OpaqueSampler(nn.Module):
    """Expose static vertical and horizontal sampling intervals to the binder."""

    def __init__(self, step):
        super().__init__()
        self.step = step

    def cache_fingerprint(self):
        return ("sampler", self.step)

    def forward(self, image):
        raise AssertionError("sizing executed the opaque module")


class ConcreteOnly(GeometryOperator):
    """Reject candidate probing, including fallback through concrete geometry."""

    version = 1

    def cache_fingerprint(self):
        return ("sampler-rule", self.version)

    def forward(self, context):
        raise AssertionError("sizing evaluated a candidate tile")

    def backward(self, context, forward, output_lost):
        raise AssertionError("sizing propagated a concrete dependency")

    def output_size(self, input_sizes, metadata):
        raise AssertionError("sizing queried an image size")


class SampleAndAttend(ConcreteOnly):
    """Supply a one-tap sampler followed by a 3 by 5 centered neighborhood."""

    def tile_rule(self, call):
        return TileRule.window(1, stride=call.configuration.step).then(
            TileRule.neighborhood((3, 5))
        )


def _bind(provider, step):
    registry = default_registry()
    registry.register_module(OpaqueSampler, geometry=provider, leaf=True)
    trace = trace_calls(OpaqueSampler(step), registry)
    call, = bind_calls(trace)
    assert call.input_ids == (trace.image,)
    return call, trace


def _requirements(call, trace):
    return derive_requirements(
        (call,), trace.image, trace.heads, trace.paths, trace.head_groups,
    )


def test_local_configuration_sets_minimum_without_candidate_evaluation():
    """Keep the tap spacing local even when a registry shares a provider."""
    provider = SampleAndAttend()
    call, trace = _bind(provider, (2, 3))
    other, other_trace = _bind(provider, (3, 2))

    # Three rows at 0, 2, 4 and five columns at 0, 3, 6, 9, 12 retain
    # one usable query at (1, 2) on the sampled grid.
    requirements = _requirements(call, trace)
    assert requirements.minimum_tile_size == (5, 13)
    assert requirements.required_input_alignment == (2, 3)
    assert requirements.tile_multiple == (1, 1)
    requirements.check((5, 13))
    requirements.check((10**9, 10**9 + 1))
    with pytest.raises(InvalidTileError, match="height 4.*at least 5"):
        requirements.check((4, 13))
    with pytest.raises(InvalidTileError, match="width 12.*at least 13"):
        requirements.check((5, 12))

    # The same provider receives the second module's own configuration.
    assert _requirements(other, other_trace).minimum_tile_size == (7, 9)
    assert provider.tile_rule(call).fingerprint() != provider.tile_rule(other).fingerprint()


def test_concrete_geometry_alone_cannot_certify_a_minimum():
    call, trace = _bind(ConcreteOnly(), (2, 3))
    with pytest.raises(UnsupportedGeometryError, match="tile_rule") as missing:
        _requirements(call, trace)
    assert missing.value.target == call.target
    assert missing.value.call_id == call.call_id
    assert "tile_rule(call)" in missing.value.remedy
