"""Metadata-only analytical cache controls."""

from types import SimpleNamespace

import pytest
from torch import nn

from lightstream.core.analytical_geometry.cache import (
    analytical_fingerprint, decode_analytical_cache, encode_analytical_cache,
)
from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.tracer import TraceCall
from lightstream.core.registry import OperatorRegistration

pytestmark = pytest.mark.cpu_safe


def fixture():
    from lightstream.core.analytical_geometry.alignment import finalize_plan
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    trace = trace_calls(nn.Sequential(nn.Identity()), default_registry())
    bound, calls = plan_resolved_trace(trace, (8, 10), 3)
    plan, _ = finalize_plan(bound, calls, (1, 1))
    return trace, calls, plan


def config(call):
    return ("static",)


def test_data_round_trip_rebinds_sizes_and_rejects_stale_identity():
    trace, calls, plan = fixture()
    cache = encode_analytical_cache(trace, calls, plan, (8, 10), 3, config)
    bound = decode_analytical_cache(cache, trace, calls, (8, 10), 3, config)
    assert bound.output_sizes((11, 13)) == ((11, 13),)
    assert bound.geometry.minimum_tile_size == (1, 1)
    assert bound.geometry.safe_step == (8, 10)
    assert bound.geometry.input_dependency == (trace.image, (0, 0, 0, 0))
    with pytest.raises(ValueError, match="fingerprint"):
        decode_analytical_cache(cache, trace, calls, (9, 10), 3, config)
    with pytest.raises(ValueError, match="schema"):
        decode_analytical_cache({"engine_cache_version": 1}, trace, calls, (8, 10), 3, config)


def test_provider_version_and_unverifiable_configuration_rejected():
    trace, calls, _ = fixture()
    for provider in (ConvolutionGeometry(), InterpolationGeometry(), NeighborhoodAttentionGeometry()):
        assert provider.version == 1
    registration = OperatorRegistration("module", nn.Identity, object())
    from dataclasses import replace
    trace = replace(trace, calls=(replace(trace.calls[0], registration=registration),))
    with pytest.raises(ValueError, match="provider version"):
        analytical_fingerprint(trace, calls, (8, 10), 3, config)
    trace, calls, _ = fixture()
    with pytest.raises(ValueError, match="unverifiable"):
        analytical_fingerprint(trace, calls, (8, 10), 3, lambda call: object())

def test_cache_rejects_corruption_types_and_recomputed_malformed_plan():
    from lightstream.core.analytical_geometry.cache import _digest
    trace, calls, plan = fixture()
    cache = encode_analytical_cache(trace, calls, plan, (8, 10), 3, config)
    changed = dict(cache, plan=cache["plan"][:-1] + ((trace.image, (0, 0, 0, 1)),))
    with pytest.raises(ValueError, match="digest"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
    malformed = list(cache["plan"])
    malformed[1] = ((True,) + malformed[1][0][1:],)
    malformed = tuple(malformed)
    changed = dict(cache, plan=malformed, digest=_digest(malformed))
    with pytest.raises(ValueError, match="grid dimensions"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
    changed = dict(cache, plan=list(cache["plan"]))
    with pytest.raises(ValueError, match="immutable data"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
    changed = dict(cache, schema=True)
    with pytest.raises(ValueError, match="schema"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
