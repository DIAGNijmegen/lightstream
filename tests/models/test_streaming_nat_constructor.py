import copy

import pytest
import torch
from torch import nn

pytest.importorskip("timm")

from lightstream.core.layers import NeighborhoodAttention2D, StreamingNeighborhoodAttention2D
from lightstream.models.nat import factories as nat_factories


pytestmark = pytest.mark.cpu_safe


@pytest.fixture(autouse=True)
def reject_model_forward(monkeypatch):
    """The named factory must inspect only its supplied leaf's shape metadata."""
    def forbidden(*args, **kwargs):
        pytest.fail("factory touched an attention backend or neural forward")
    monkeypatch.setattr(nn.Linear, "forward", forbidden)
    monkeypatch.setattr(NeighborhoodAttention2D, "forward", forbidden)


class _MinimalNattenAttention(nn.Module):
    """NHWC attention-shaped backend with NATTEN's projection attributes."""
    kernel_size = 3
    dilation = 1

    def __init__(self, channels=3):
        super().__init__()
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)

    def forward(self, inputs):
        query, _, _ = self.qkv(inputs).chunk(3, dim=-1)
        return self.proj(query)


def _source():
    return nn.Sequential(NeighborhoodAttention2D(attention=_MinimalNattenAttention()))


def test_streaming_nat_cold_plan_preserves_natten_projections(monkeypatch):
    source = _source()
    original_attention = source[0].attention
    original_qkv_type, original_proj_type = type(original_attention.qkv), type(original_attention.proj)
    original_qkv_shapes = [parameter.shape for parameter in original_attention.qkv.parameters()]
    original_proj_shapes = [parameter.shape for parameter in original_attention.proj.parameters()]
    monkeypatch.setattr(nat_factories.models, "nchw_nat_nano", lambda **kwargs: copy.deepcopy(source))

    engine = nat_factories.streaming_nat_nano(tile_size=8, pretrained=False, verbose=False,
        mean=(0, 0, 0), std=(1, 1, 1))
    streamed_attention = engine.stream_module[0]
    assert engine._analytical_cache_generated
    assert engine.get_tile_cache()["plan"]
    assert isinstance(streamed_attention, StreamingNeighborhoodAttention2D)
    qkv, proj = streamed_attention.attention.qkv, streamed_attention.attention.proj
    assert type(qkv) is original_qkv_type and type(proj) is original_proj_type
    assert [parameter.shape for parameter in qkv.parameters()] == original_qkv_shapes
    assert [parameter.shape for parameter in proj.parameters()] == original_proj_shapes


def test_named_nat_factory_uses_supplied_geometry_cache(monkeypatch):
    source = _source()
    monkeypatch.setattr(nat_factories.models, "nchw_nat_nano", lambda **kwargs: copy.deepcopy(source))
    first = nat_factories.streaming_nat_nano(tile_size=8, pretrained=False, verbose=False,
        mean=(0, 0, 0), std=(1, 1, 1))
    cache = first.get_tile_cache()
    from lightstream.core.analytical_geometry import cache as cache_api
    def forbidden(*args, **kwargs):
        pytest.fail("a verified supplied plan must skip analytical generation")

    monkeypatch.setattr(cache_api, "encode_analytical_cache", forbidden)
    engine = nat_factories.streaming_nat_nano(tile_size=8, pretrained=False, verbose=False,
        mean=(0, 0, 0), std=(1, 1, 1), tile_cache=cache, cache_only=True)
    assert isinstance(engine.stream_module[0], StreamingNeighborhoodAttention2D)
    assert engine._analytical_cache_generated is False
    assert engine.get_tile_cache() == cache
