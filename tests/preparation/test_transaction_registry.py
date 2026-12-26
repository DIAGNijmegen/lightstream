"""Production registry and binding checks without model execution."""

import pytest
from torch import nn

from lightstream.core.defaults import default_registry, production_registry
from lightstream.core.layers import (
    LayerScale, StreamingConv2d, StreamingLayerScale, StreamingMerge,
)
from lightstream.core.reducers.adapter import ReducerAdapter
from lightstream.core.reducers.base import AdditiveReducer


pytestmark = pytest.mark.cpu_safe


class StubReducer(AdditiveReducer):
    def compute_tile_statistics(self, *inputs, valid_mask=None):
        raise AssertionError("metadata-only test")

    def compute_image_result(self, *statistics):
        raise AssertionError("metadata-only test")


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


def test_merge_boundary_retains_identity_and_mode():
    merge = StreamingMerge("multiply")
    merge.eval()
    layer = StreamingMerge.from_reference(merge, object())
    assert layer is merge and layer.to_reference() is merge
    assert layer.mode == "multiply" and not layer.training


def test_reducer_binding_keeps_original_object_and_state():
    registry = production_registry()
    reducer = StubReducer()
    reducer.eval()
    assert registry.resolve_module(reducer).streaming_layer is ReducerAdapter
    adapter = ReducerAdapter.from_reference(reducer, object())
    assert adapter.reducer is reducer and not adapter.training
    assert adapter.to_reference() is reducer
    assert not reducer.training


def test_reducer_payload_order_and_repeated_occurrences():
    first, second = object(), object()
    payload = (first, second, first)
    parsed = ReducerAdapter._parse_reducer_input_tiles(payload)
    assert parsed == payload
    assert parsed[0] is parsed[2] and parsed[1] is second
