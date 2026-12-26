"""Production registry and binding checks without model execution."""

import pytest
from torch import nn

from lightstream.core.defaults import default_registry, production_registry
from lightstream.core.layers import (
    LayerScale, StreamingConv2d, StreamingLayerScale, StreamingMerge,
)
from lightstream.core.reducers.adapter import ReducerAdapter
from lightstream.core.reducers.base import AdditiveReducer





class StubReducer(AdditiveReducer):
    def compute_tile_statistics(self, *inputs, valid_mask=None):
        raise AssertionError("metadata-only test")

    def compute_image_result(self, *statistics):
        raise AssertionError("metadata-only test")


@pytest.mark.cpu_safe
def test_production_registry_is_fresh_and_separate_from_defaults():
    generic = default_registry()
    first = production_registry()
    second = production_registry()
    assert generic.resolve_module(nn.Conv2d).streaming_layer is None
    assert first.resolve_module(nn.Conv2d).streaming_layer is StreamingConv2d
    assert second.resolve_module(nn.Conv2d).streaming_layer is StreamingConv2d
    assert first.resolve_module(LayerScale).streaming_layer is StreamingLayerScale
    assert generic.resolve_module(LayerScale) is None
    first.register_module(nn.Conv2d, geometry=object(), replace=True)
    assert second.resolve_module(nn.Conv2d).streaming_layer is StreamingConv2d


@pytest.mark.cpu_safe
def test_merge_boundary_retains_identity_and_mode():
    merge = StreamingMerge("multiply")
    merge.eval()
    layer = StreamingMerge.from_reference(merge, object())
    assert layer is merge and layer.to_reference() is merge
    assert layer.mode == "multiply" and not layer.training


@pytest.mark.cpu_safe
def test_reducer_binding_keeps_original_object_and_state():
    registry = production_registry()
    reducer = StubReducer()
    reducer.eval()
    assert registry.resolve_module(reducer).streaming_layer is ReducerAdapter
    adapter = ReducerAdapter.from_reference(reducer, object())
    assert adapter.reducer is reducer and not adapter.training
    assert adapter.to_reference() is reducer
    assert not reducer.training


@pytest.mark.cpu_safe
def test_reducer_payload_order_and_repeated_occurrences():
    first, second = object(), object()
    payload = (first, second, first)
    parsed = ReducerAdapter._parse_reducer_input_tiles(payload)
    assert parsed == payload
    assert parsed[0] is parsed[2] and parsed[1] is second


@pytest.mark.cpu_safe
def test_layer_scale_validation_checks_layout_and_broadcast():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
    from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
    from lightstream.core.analytical_geometry.rules import Spatial
    from lightstream.core.geometry import Lost

    grid = Spatial(8, 9, 4, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    provider = production_registry().resolve_module(LayerScale).geometry
    def call(shape, source):
        return OperatorContext("scale", "scale_1", (Operand("x"),), (),
                               (SpatialOperand("x", source),), LayerScale(shape))
    assert provider.forward(call((4, 1, 1), grid)).output == grid
    channel_last = replace(grid, layout="NHWC")
    assert provider.forward(call((4,), channel_last)).output == channel_last
    for shape, source in (((4,), grid), ((5, 1, 1), grid), ((4,), replace(grid, layout="NNHW"))):
        with pytest.raises(UnsupportedGeometryError, match="scale_1"):
            provider.forward(call(shape, source))


@pytest.mark.cpu_safe
def test_reducer_hook_and_mixed_child_mode_round_trip():
    reducer = StubReducer()
    reducer.train()
    reducer.add_module("child", nn.Identity().eval())
    adapter = ReducerAdapter.from_reference(reducer, None)
    assert adapter.training and not adapter.child.training
    handle = adapter.register_full_backward_hook(lambda module, grad_in, grad_out: None)
    restored = adapter.to_reference()
    assert restored is reducer and restored._is_full_backward_hook is True
    assert restored._backward_hooks is adapter._backward_hooks
    assert restored.training and not restored.child.training
    handle.remove()
    assert not restored._backward_hooks


@pytest.mark.cuda
def test_cuda_reducer_payload_order_and_distinct_views():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    adapter = ReducerAdapter.from_reference(StubReducer(), None).cuda()
    a = torch.full((1, 1, 2, 2), 3.0, device="cuda", dtype=torch.float64)
    b = torch.full_like(a, 7.0)
    payload = adapter(a, b, a)
    assert len(payload) == 3
    assert torch.equal(payload[0], a) and torch.equal(payload[1], b) and torch.equal(payload[2], a)
    assert payload[0] is not payload[2]


@pytest.mark.cpu_safe
def test_repeated_stateless_merge_traces_as_two_leaf_calls():
    from lightstream.core.analytical_geometry.tracer import trace_calls

    class RepeatedMerge(nn.Module):
        def __init__(self):
            super().__init__()
            self.merge = StreamingMerge("add")

        def forward(self, image):
            return self.merge(self.merge(image, image), image)

    registry = production_registry()
    registration = registry.resolve_module(StreamingMerge)
    assert registration.leaf and registration.streaming_layer is None
    trace = trace_calls(RepeatedMerge(), registry)
    calls = [call for call in trace.calls if call.target == "merge"]
    assert len(calls) == 2
    assert calls[0].call_id != calls[1].call_id
    assert all(call.registration.streaming_layer is None for call in calls)
