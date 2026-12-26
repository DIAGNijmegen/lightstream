"""Installation contracts that do not execute a model forward."""

import pytest
from torch import nn

from lightstream.core.layers.layer_norm import ChannelLayerNorm, StreamingChannelLayerNorm
from lightstream.core.layers.layer_scale import LayerScale, StreamingLayerScale


pytestmark = pytest.mark.cpu_safe


@pytest.mark.parametrize("affine", [True, False])
def test_channel_norm_round_trip_preserves_child_and_mode(affine):
    native = ChannelLayerNorm(4, elementwise_affine=affine)
    native.norm = nn.LayerNorm(4, eps=0.25, elementwise_affine=affine)
    native.eval()
    child = native.norm
    streaming = StreamingChannelLayerNorm.from_reference(native, None)
    assert streaming.norm is child
    assert streaming.eps == 0.25
    assert not streaming.training
    assert streaming.to_reference() is native
    assert native.norm is child
    assert native.norm.weight is child.weight


def test_scale_round_trip_retains_parameter_and_reference():
    native = LayerScale((1, 4, 1, 1), 0.5)
    native.eval()
    weight = native.weight
    streaming = StreamingLayerScale.from_reference(native, None)
    assert streaming.weight is weight
    assert not streaming.training
    assert streaming.to_reference() is native
    assert native.weight is weight


def test_changed_normalization_shape_is_rejected():
    native = ChannelLayerNorm(4)
    native.norm = nn.LayerNorm(5)
    with pytest.raises(ValueError, match="normalized_shape"):
        StreamingChannelLayerNorm.from_reference(native, None)
