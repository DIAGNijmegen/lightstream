"""Installation contracts that do not execute a model forward."""

import pytest
import torch
from torch import nn

from lightstream.core.layers.layer_norm import ChannelLayerNorm, StreamingChannelLayerNorm
from lightstream.core.layers.layer_scale import LayerScale, StreamingLayerScale





@pytest.mark.cpu_safe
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


@pytest.mark.cpu_safe
def test_scale_round_trip_retains_parameter_and_reference():
    native = LayerScale((1, 4, 1, 1), 0.5)
    native.eval()
    weight = native.weight
    streaming = StreamingLayerScale.from_reference(native, None)
    assert streaming.weight is weight
    assert not streaming.training
    assert streaming.to_reference() is native
    assert native.weight is weight


@pytest.mark.cpu_safe
def test_changed_normalization_shape_is_rejected():
    native = ChannelLayerNorm(4)
    native.norm = nn.LayerNorm(5)
    with pytest.raises(ValueError, match="normalized_shape"):
        StreamingChannelLayerNorm.from_reference(native, None)


@pytest.mark.cpu_safe
@pytest.mark.parametrize("factory,streaming_type", [
    (lambda: ChannelLayerNorm(4), StreamingChannelLayerNorm),
    (lambda: LayerScale((1, 4, 1, 1)), StreamingLayerScale),
])
def test_nested_state_hooks_and_optional_lifecycle(factory, streaming_type):
    native = factory()
    native.register_buffer("extra", torch.tensor(7), persistent=False)
    child = nn.Identity()
    native.add_module("extra_child", child)
    handle = native.register_forward_hook(lambda module, args, output: None)
    wrapper = nn.Module()
    wrapper.first = native
    wrapper.second = native
    converted = streaming_type.from_reference(native, None)
    wrapper.first = converted
    wrapper.second = converted
    assert wrapper.first is wrapper.second
    assert converted.extra is native.extra
    assert converted.extra_child is child
    assert "extra" not in converted.state_dict()
    assert converted._forward_hooks is native._forward_hooks
    handle.remove()
    assert not converted._forward_hooks
    for name in ("begin_image", "end_image", "begin_pass", "end_pass", "begin_tile", "end_tile"):
        assert not hasattr(converted, name)
    wrapper.first = converted.to_reference()
    wrapper.second = wrapper.first
    assert wrapper.first is wrapper.second is native
    assert native.extra_child is child


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("height,width", [(12, 12), (13, 15), (17, 19), (24, 24), (33, 35)])
def test_fp64_shared_branch_direct_conversion(height, width):
    """Compare values and all gradients of shared branches on CUDA."""
    torch.manual_seed(127)
    native_norm = ChannelLayerNorm(4).double().cuda()
    native_scale = LayerScale((1, 4, 1, 1), 0.5).double().cuda()
    import copy
    norm = copy.deepcopy(native_norm)
    scale = copy.deepcopy(native_scale)
    streaming_norm = StreamingChannelLayerNorm.from_reference(norm, None)
    streaming_scale = StreamingLayerScale.from_reference(scale, None)
    x = torch.randn(1, 4, height, width, device="cuda", dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    upstream = torch.randn_like(x)
    expected = native_scale(native_norm(x)) + native_norm(x)
    actual = streaming_scale(streaming_norm(y)) + streaming_norm(y)
    expected.backward(upstream)
    actual.backward(upstream)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(y.grad, x.grad, rtol=1e-9, atol=1e-11)
    for actual_param, expected_param in zip(streaming_norm.parameters(), native_norm.parameters()):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(streaming_scale.weight.grad, native_scale.weight.grad, rtol=1e-9, atol=1e-11)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_invalid_scale_broadcast_preserves_value_error_cause():
    scale = StreamingLayerScale.from_reference(LayerScale((1, 5, 1, 1)).cuda(), None)
    x = torch.ones(1, 4, 2, 2, device="cuda", dtype=torch.float64)
    with pytest.raises(ValueError, match="cannot broadcast") as error:
        scale(x)
    assert isinstance(error.value.__cause__, RuntimeError)
