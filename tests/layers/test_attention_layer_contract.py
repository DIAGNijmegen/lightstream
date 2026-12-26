"""Attention conversion and lifecycle checks without backend execution."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream.core.geometry import Box, Lost, Sides
from lightstream.core.layers.attention.neighborhood import (
    NeighborhoodAttention2D, StreamingNeighborhoodAttention2D,
)
from lightstream.core.layers.neighborhood_attention import (
    NeighborhoodAttention2D as PublicAttention,
    StreamingNeighborhoodAttention2D as PublicStreamingAttention,
)


pytestmark = pytest.mark.cpu_safe


class BackendStandIn(nn.Module):
    """Store shared projection parameters without a forward implementation."""

    def __init__(self):
        super().__init__()
        self.kernel_size = (3, 5)
        self.dilation = (1, 1)
        self.qkv = nn.Linear(4, 12)
        self.proj = nn.Linear(4, 4)
        self.alias = self.qkv


def test_conversion_restores_wrapper_projections_and_metadata():
    backend = BackendStandIn()
    reference = NeighborhoodAttention2D(attention=backend)
    reference.eval()
    gradient_lost = Lost(2, 3, 4, 5)
    stride = torch.tensor([1, 2, 3])
    layer = StreamingNeighborhoodAttention2D.from_reference(
        reference, {"grad_lost": gradient_lost, "output_stride": stride},
    )
    assert layer.reference_type is NeighborhoodAttention2D
    assert PublicAttention is NeighborhoodAttention2D
    assert PublicStreamingAttention is StreamingNeighborhoodAttention2D
    assert layer.attention is backend
    assert layer.attention.qkv is layer.attention.alias
    assert layer.attention.qkv.weight is backend.qkv.weight
    assert layer.attention.proj.weight is backend.proj.weight
    assert layer.directional_spatial_support == Lost(1, 2, 1, 2)
    assert layer.grad_lost is gradient_lost
    assert layer.output_stride is stride
    assert not layer.training
    restored = layer.to_reference()
    assert restored is reference and restored.attention is backend
    assert restored.attention.qkv.weight is backend.qkv.weight
    assert restored.spatial_support == Lost(1, 2, 1, 2)
    assert not restored.training


def test_shifted_tile_snapshots_and_second_image_clears_state():
    layer = StreamingNeighborhoodAttention2D.from_reference(
        NeighborhoodAttention2D(attention=BackendStandIn())
    )
    plan = object()
    first = SimpleNamespace(input_box=Box(0, 16, 0, 16, Sides(True, True, False, False)))
    shifted = SimpleNamespace(input_box=Box(0, 16, 13, 16, Sides(False, True, True, False)))
    layer.begin_image(plan)
    layer.begin_pass(plan, "backward")
    layer.begin_tile(first)
    saved = layer.input_loc
    first.input_box.x = 7
    first.input_box.sides = Sides(False, False, False, False)
    assert (saved.y, saved.x) == (0, 0)
    assert saved.sides.left and saved.sides.top
    layer.end_tile(first)
    layer.begin_tile(shifted)
    assert (saved.y, saved.x) == (0, 0)
    assert (layer.input_loc.y, layer.input_loc.x) == (0, 13)
    assert layer.input_loc.sides.right
    layer.seen_indices.x = 23
    layer.end_tile(shifted)
    assert layer.input_loc is None
    layer.begin_pass(plan, "forward")
    assert (layer.seen_indices.y, layer.seen_indices.x) == (0, 0)
    assert layer.input_loc is None
    layer.end_image(plan)
    layer.begin_image(object())
    assert (layer.seen_indices.y, layer.seen_indices.x) == (0, 0)
    assert layer.input_loc is None


def test_conversion_preserves_mixed_backend_modes_with_shared_alias():
    backend = BackendStandIn()
    reference = NeighborhoodAttention2D(attention=backend)
    reference.train()
    backend.proj.eval()
    backend.qkv.eval()
    layer = StreamingNeighborhoodAttention2D.from_reference(reference, {})
    assert layer.training and backend.training
    assert not backend.proj.training and not backend.qkv.training
    assert backend.alias is backend.qkv and not backend.alias.training
    restored = layer.to_reference()
    assert restored is reference and restored.training
    assert restored.attention is backend and backend.training
    assert not backend.proj.training and not backend.qkv.training
    assert backend.alias is backend.qkv and not backend.alias.training
