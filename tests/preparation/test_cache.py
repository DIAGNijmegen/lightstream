"""Metadata-only analytical cache controls."""

import pytest
import torch
from torch import nn

from lightstream.core.analytical_geometry.cache import (
    analytical_fingerprint, decode_analytical_cache, encode_analytical_cache,
)
from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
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


class _BufferedScale(nn.Module):
    """Trace a scalar view of a buffer without running any numerical layers."""

    def __init__(self):
        super().__init__()
        self.register_buffer("fusion_weights", torch.empty(1, device="meta"))
        self.register_buffer("_tensor_constant0", torch.empty((), device="meta"))
        self.register_buffer("_lightstream_fx_constant0", torch.empty((), device="meta"))
        self.identity = nn.Identity()
        self.fail = False

    def forward(self, image):
        result = self.fusion_weights[0] * self.identity(image)
        if self.fail:
            raise RuntimeError("failure after lifting a constant")
        return result


def _vary_fx_names(monkeypatch):
    """Make reliance on the default FX allocator observable on a warm trace."""
    from itertools import count

    reserve = torch.fx.Tracer.get_fresh_qualname
    indices = count()

    def reserve_distinct(tracer, prefix):
        return reserve(tracer, f"{prefix}capture_{next(indices)}_")

    monkeypatch.setattr(torch.fx.Tracer, "get_fresh_qualname", reserve_distinct)


def test_lifted_buffer_preserves_model_and_strict_cache_identity(monkeypatch):
    """Strict reuse ignores FX reservations while preserving named tensor identity."""
    from copy import deepcopy

    from lightstream.core.analytical_geometry.binding import bind_calls
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    model = _BufferedScale()
    original_names = set(vars(model))
    weights = model.fusion_weights
    sentinel = model._tensor_constant0
    _vary_fx_names(monkeypatch)
    trace = trace_calls(model, default_registry())
    assert set(vars(model)) == original_names
    assert model.fusion_weights is weights and model._tensor_constant0 is sentinel
    assert trace.graph.get_submodule("identity") is model.identity
    (target,) = (node.target for node in trace.graph.graph.nodes if node.op == "get_attr")
    assert target not in ("_tensor_constant0", "_lightstream_fx_constant0")
    assert not hasattr(model, target)
    assert getattr(trace.graph, target).shape == ()

    _, calls = plan_resolved_trace(trace, (8, 10), 3)
    cache = encode_analytical_cache(trace, calls, (8, 10), 3)
    for candidate in (model, deepcopy(model)):
        fresh = trace_calls(candidate, default_registry())
        bound = decode_analytical_cache(cache, fresh, bind_calls(fresh), (8, 10), 3)
        assert bound.output_sizes((11, 13)) == ((11, 13),)
        assert not hasattr(candidate, target)
        assert [node.target for node in fresh.graph.graph.nodes if node.op == "get_attr"] == [target]

    # A stable graph-local name must still carry the dtype check.
    changed = trace_calls(model.double(), default_registry())
    with pytest.raises(ValueError, match="fingerprint"):
        decode_analytical_cache(cache, changed, bind_calls(changed), (8, 10), 3)

    # A model-owned name still identifies a specific input, even when it
    # resembles an FX constant and the other buffer has identical metadata.
    class NamedScale(_BufferedScale):
        def forward(self, image):
            return getattr(self, self.scale_name) * self.identity(image)

    named = NamedScale()
    named.register_buffer("_tensor_constant1", torch.empty_like(named._tensor_constant0))
    named.scale_name = "_tensor_constant0"
    first = trace_calls(named, default_registry())
    _, named_calls = plan_resolved_trace(first, (8, 10), 3)
    named_cache = encode_analytical_cache(first, named_calls, (8, 10), 3)
    named.scale_name = "_tensor_constant1"
    second = trace_calls(named, default_registry())
    with pytest.raises(ValueError, match="fingerprint"):
        decode_analytical_cache(named_cache, second, bind_calls(second), (8, 10), 3)


def test_geometry_inspection_preserves_strict_gate_cache_across_copies(monkeypatch):
    """Inspect an indexed fusion weight before copying the oracle and live model."""
    from copy import deepcopy

    from lightstream.core.analytical_geometry.binding import bind_calls
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    model = _BufferedScale()
    sentinel = model._tensor_constant0
    weights = model.fusion_weights
    original_names = set(vars(model))
    _vary_fx_names(monkeypatch)
    inspection = trace_calls(model, default_registry())
    (target,) = (node.target for node in inspection.graph.graph.nodes if node.op == "get_attr")
    assert getattr(inspection.graph, target).shape == ()
    assert not hasattr(model, target)
    assert set(vars(model)) == original_names
    assert model._tensor_constant0 is sentinel and model.fusion_weights is weights
    assert inspection.graph.get_submodule("identity") is model.identity

    # Match the CUDA gate oracle: the live copy exists before the cache is
    # encoded from a separate copy of the same inspected model.
    original = deepcopy(model)
    live = deepcopy(original)
    cold = trace_calls(deepcopy(original), default_registry())
    _, calls = plan_resolved_trace(cold, (8, 10), 3)
    cache = encode_analytical_cache(cold, calls, (8, 10), 3)
    fresh = trace_calls(live, default_registry())
    bound = decode_analytical_cache(cache, fresh, bind_calls(fresh), (8, 10), 3)
    assert bound.output_sizes((11, 13)) == ((11, 13),)
    assert fresh.graph.get_submodule("identity") is live.identity
    assert all(not hasattr(candidate, target) for candidate in (model, original, live))


def test_failed_symbolic_trace_releases_only_fx_constants():
    """Release lifted tensors even when forward aborts before graph construction."""
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    model = _BufferedScale()
    weights = model.fusion_weights
    sentinel = model._tensor_constant0
    original_names = set(vars(model))
    model.fail = True
    with pytest.raises(RuntimeError, match="failure after lifting a constant"):
        trace_calls(model, default_registry())
    assert set(vars(model)) == original_names
    assert model.fusion_weights is weights and model._tensor_constant0 is sentinel


def test_data_round_trip_rebinds_sizes_and_rejects_stale_identity():
    trace, calls, plan = fixture()
    cache = encode_analytical_cache(trace, calls, (8, 10), 3, config)
    assert cache["schema"] == 3
    with pytest.raises(ValueError, match="schema"):
        decode_analytical_cache(dict(cache, schema=2), trace, calls, (8, 10), 3, config)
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
    assert ConvolutionGeometry.version == 2
    assert InterpolationGeometry.version == 1
    assert NeighborhoodAttentionGeometry.version == 1
    registration = OperatorRegistration("module", nn.Identity, object())
    from dataclasses import replace
    trace = replace(trace, calls=(replace(trace.calls[0], registration=registration),))
    with pytest.raises(ValueError, match="provider version"):
        analytical_fingerprint(trace, calls, (8, 10), 3, config)
    trace, calls, _ = fixture()
    with pytest.raises(ValueError, match="unverifiable"):
        analytical_fingerprint(trace, calls, (8, 10), 3, lambda call: object())


def test_cache_rejects_changed_provider_version(monkeypatch):
    trace, calls, _ = fixture()
    cache = encode_analytical_cache(trace, calls, (8, 10), 3, config)
    provider_class = type(trace.calls[0].registration.geometry)
    monkeypatch.setattr(provider_class, "version", provider_class.version + 1)

    with pytest.raises(ValueError, match="fingerprint"):
        decode_analytical_cache(cache, trace, calls, (8, 10), 3, config)


def test_cache_rejects_corruption_types_and_recomputed_malformed_plan():
    from lightstream.core.analytical_geometry.cache import _digest
    trace, calls, plan = fixture()
    cache = encode_analytical_cache(trace, calls, (8, 10), 3, config)
    changed = dict(cache, plan=cache["plan"][:-1] + ((trace.image, (0, 0, 0, 1)),))
    with pytest.raises(ValueError, match="digest"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
    malformed = list(cache["plan"])
    malformed[1] = ((True,) + malformed[1][0][1:],)
    malformed = tuple(malformed)
    changed = dict(cache, plan=malformed, digest=_digest((cache["schema"], cache["fingerprint"], malformed)))
    with pytest.raises(ValueError, match="grid dimensions"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
    changed = dict(cache, plan=list(cache["plan"]))
    with pytest.raises(ValueError, match="immutable data"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)
    changed = dict(cache, schema=True)
    with pytest.raises(ValueError, match="schema"):
        decode_analytical_cache(changed, trace, calls, (8, 10), 3, config)


def test_nested_output_with_repeated_head_round_trips():
    from lightstream.core.analytical_geometry.alignment import finalize_plan
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    class Nested(nn.Module):
        def __init__(self):
            super().__init__()
            self.identity = nn.Identity()

        def forward(self, image):
            value = self.identity(image)
            return {"group": [value, {"again": value}]}

    trace = trace_calls(Nested(), default_registry())
    bound, calls = plan_resolved_trace(trace, (8, 10), 3)
    plan, _ = finalize_plan(bound, calls, (1, 1))
    cache = encode_analytical_cache(trace, calls, (8, 10), 3, config)
    restored = decode_analytical_cache(cache, trace, calls, (8, 10), 3, config)
    assert restored.geometry.output_spec == plan.output_spec
    assert len(trace.heads) == 2 and trace.heads[0] == trace.heads[1]
    assert restored.output_sizes((11, 13)) == ((11, 13), (11, 13))


def test_unfinalized_and_invalid_plan_fields_are_rejected():
    from lightstream.core.analytical_geometry.cache import _digest
    trace, calls, plan = fixture()
    cache = encode_analytical_cache(trace, calls, (8, 10), 3, config)
    for index, replacement in ((7, None), (9, None), (10, None)):
        payload = list(cache["plan"])
        payload[index] = replacement
        payload = tuple(payload)
        edited = dict(cache, plan=payload, digest=_digest((cache["schema"], cache["fingerprint"], payload)))
        with pytest.raises(ValueError):
            decode_analytical_cache(edited, trace, calls, (8, 10), 3, config)
    payload = list(cache["plan"])
    payload[8], payload[9] = (2, 2), (3, 4)
    payload = tuple(payload)
    with pytest.raises(ValueError, match="multiple"):
        decode_analytical_cache(dict(cache, plan=payload, digest=_digest((cache["schema"], cache["fingerprint"], payload))),
                                trace, calls, (8, 10), 3, config)
    payload = list(cache["plan"])
    initial = list(payload[1][0])
    initial[4] = (1, 0)
    payload[1] = (tuple(initial),)
    payload = tuple(payload)
    with pytest.raises(ValueError, match="initial grid"):
        decode_analytical_cache(dict(cache, plan=payload, digest=_digest((cache["schema"], cache["fingerprint"], payload))),
                                trace, calls, (8, 10), 3, config)


def test_cache_splice_and_forged_constraints_are_rejected():
    from lightstream.core.analytical_geometry.cache import _digest
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    def make(stride):
        trace = trace_calls(nn.Sequential(nn.Conv2d(1, 1, 1, stride=stride)), default_registry())
        _, calls = plan_resolved_trace(trace, (8, 10), 1)
        return trace, calls, encode_analytical_cache(trace, calls, (8, 10), 1)

    first_trace, first_calls, first = make(1)
    second_trace, second_calls, second = make(2)
    splice = dict(second, plan=first["plan"], digest=first["digest"])
    with pytest.raises(ValueError, match="digest"):
        decode_analytical_cache(splice, second_trace, second_calls, (8, 10), 1)
    fresh_trace, fresh_calls, _ = make(1)
    restored = decode_analytical_cache(first, fresh_trace, fresh_calls, (8, 10), 1)
    assert restored.output_sizes((11, 13)) == ((11, 13),)
    for index, value in ((7, (9, 1)), (10, (first_trace.image, (8, 0, 0, 0)))):
        payload = list(first["plan"])
        payload[index] = value
        payload = tuple(payload)
        digest = _digest((first["schema"], first["fingerprint"], payload))
        with pytest.raises(ValueError):
            decode_analytical_cache(dict(first, plan=payload, digest=digest),
                                    first_trace, first_calls, (8, 10), 1)
    payload = list(first["plan"])
    records = list(payload[0])
    record = list(records[0])
    record[4] = record[4] + (("forged", 1),)
    records[0] = tuple(record)
    payload[0] = tuple(records)
    payload = tuple(payload)
    digest = _digest((first["schema"], first["fingerprint"], payload))
    with pytest.raises(ValueError, match="metadata"):
        decode_analytical_cache(dict(first, plan=payload, digest=digest),
                                first_trace, first_calls, (8, 10), 1)


def test_fresh_external_provider_is_rebound_without_propagation():
    from lightstream.core.analytical_geometry.binding import bind_calls
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    class Provider(PointwiseGeometry):
        version = 1

        def __init__(self, trap):
            super().__init__()
            self.trap = trap

        def cache_fingerprint(self):
            return ("same-rule",)

        def forward(self, context):
            if self.trap:
                raise AssertionError("cache hit propagated forward")
            return super().forward(context)

        def backward(self, context, forward, output_lost):
            if self.trap:
                raise AssertionError("cache hit propagated backward")
            return super().backward(context, forward, output_lost)

        def output_size(self, sizes, metadata):
            if not self.trap:
                raise AssertionError("stale provider used")
            return sizes[0]

    def make(trap):
        registry = default_registry()
        registry.register_module(nn.Identity, geometry=Provider(trap), leaf=True,
                                 module_configuration=lambda module: (), replace=True)
        trace = trace_calls(nn.Sequential(nn.Identity()), registry)
        return trace, bind_calls(trace)

    first_trace, first_calls = make(False)
    cache = encode_analytical_cache(first_trace, first_calls, (8, 10), 3)
    fresh_trace, fresh_calls = make(True)
    restored = decode_analytical_cache(cache, fresh_trace, fresh_calls, (8, 10), 3)
    assert restored.output_sizes((11, 13)) == ((11, 13),)
    rebound = decode_analytical_cache(cache, fresh_trace, first_calls, (8, 10), 3)
    assert rebound.output_sizes((11, 13)) == ((11, 13),)
    missing = default_registry()
    missing._modules.pop(nn.Identity)
    with pytest.raises(ValueError, match="Unsupported FX node"):
        trace_calls(nn.Sequential(nn.Identity()), missing)


def test_reversed_dependencies_rebind_and_duplicate_or_empty_bounds_fail():
    from lightstream.core.analytical_geometry.binding import bind_calls
    from lightstream.core.analytical_geometry.cache import _digest
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry

    class Fork(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Identity()
            self.right = nn.Identity()

        def forward(self, image):
            return self.left(image) + self.right(image)

    trace = trace_calls(Fork(), default_registry())
    calls = bind_calls(trace)
    cache = encode_analytical_cache(trace, calls, (8, 10), 3)
    entries = list(cache["plan"][0])
    record = list(entries[-1])
    metadata = dict(record[4])
    dependencies = metadata["operand_dependencies"]
    assert len(dependencies) == 2

    def edited(operands):
        changed_metadata = tuple((name, operands if name == "operand_dependencies" else value)
                                 for name, value in record[4])
        changed_record = tuple(record[:4] + [changed_metadata])
        changed_entries = tuple(entries[:-1] + [changed_record])
        payload = (changed_entries,) + cache["plan"][1:]
        return dict(cache, plan=payload,
                    digest=_digest((cache["schema"], cache["fingerprint"], payload)))

    restored = decode_analytical_cache(edited(tuple(reversed(dependencies))), trace, calls, (8, 10), 3)
    assert restored.output_sizes((11, 13)) == ((11, 13),)
    with pytest.raises(ValueError, match="operand dependencies"):
        decode_analytical_cache(edited((dependencies[0], dependencies[0])), trace, calls, (8, 10), 3)
    oversized = ((dependencies[0][0], (8, 0, 0, 0)), dependencies[1])
    with pytest.raises(ValueError, match="consumes input grid"):
        decode_analytical_cache(edited(oversized), trace, calls, (8, 10), 3)
