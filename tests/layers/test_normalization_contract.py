"""Metadata-only installation checks and CUDA-only FP64 execution controls."""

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
    from types import SimpleNamespace

    from lightstream.core.engine.preparation import InstallationTransaction

    native = ChannelLayerNorm(4)
    native.norm = nn.LayerNorm(5)
    with pytest.raises(ValueError, match="normalized_shape"):
        StreamingChannelLayerNorm.from_reference(native, None)

    # A rejected second call must leave the preceding tied scale and its users intact.
    scale = LayerScale((1, 4, 1, 1)).double().eval()
    owner = nn.Module()
    owner.first = owner.alias = scale
    owner.second = native
    parameter = scale.weight
    parameter.grad = torch.ones_like(parameter)
    gradient = parameter.grad
    handle = scale.register_forward_hook(lambda module, args, output: None)
    hooks = scale._forward_hooks

    def call(name, target, streaming_layer):
        return SimpleNamespace(
            call_id=name, target=target, kind="call_module",
            registration=SimpleNamespace(streaming_layer=streaming_layer),
        )

    trace = SimpleNamespace(
        graph=None, calls=(
            call("a", "first", StreamingLayerScale),
            call("b", "second", StreamingChannelLayerNorm),
        ),
    )
    transaction = InstallationTransaction(owner, trace, {"a": None, "b": None})
    with pytest.raises(ValueError, match="normalized_shape"):
        transaction.install()
    assert owner.first is owner.alias is scale and owner.second is native
    assert scale.weight is parameter and parameter.grad is gradient and not scale.training
    assert scale._forward_hooks is hooks and handle.id in hooks
    handle.remove()
    assert not scale._forward_hooks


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
def test_invalid_scale_broadcast_preserves_value_error_cause():
    scale = StreamingLayerScale.from_reference(LayerScale((1, 5, 1, 1)).cuda(), None)
    x = torch.ones(1, 4, 2, 2, device="cuda", dtype=torch.float64)
    with pytest.raises(ValueError, match="cannot broadcast") as error:
        scale(x)
    assert isinstance(error.value.__cause__, RuntimeError)


@pytest.mark.cpu_safe
@pytest.mark.parametrize("factory,streaming_type", [
    (lambda: ChannelLayerNorm(4), StreamingChannelLayerNorm),
    (lambda: LayerScale((1, 4, 1, 1)), StreamingLayerScale),
])
def test_full_backward_hook_state_round_trip(factory, streaming_type):
    native = factory()
    native.train()
    if isinstance(native, ChannelLayerNorm):
        native.norm.eval()
    keys = set(native.state_dict())
    count = len(list(native.parameters()))
    first = native.register_full_backward_hook(lambda module, grad_in, grad_out: None)
    converted = streaming_type.from_reference(native, None)
    assert converted.training and converted._is_full_backward_hook is True
    if isinstance(native, ChannelLayerNorm):
        assert not converted.norm.training
    assert set(converted.state_dict()) == keys
    assert len(list(converted.parameters())) == count
    first.remove()
    assert not converted._backward_hooks
    second = converted.register_full_backward_hook(lambda module, grad_in, grad_out: None)
    restored = converted.to_reference()
    assert restored._is_full_backward_hook is True
    assert restored._backward_hooks is converted._backward_hooks
    assert set(restored.state_dict()) == keys
    assert len(list(restored.parameters())) == count
    if isinstance(native, ChannelLayerNorm):
        assert restored.training and not restored.norm.training
    second.remove()
    assert not restored._backward_hooks


@pytest.mark.cpu_safe
@pytest.mark.parametrize("kind", ["forward", "forward_pre", "backward", "backward_pre"])
def test_child_hooks_preserved_through_installation(kind):
    native = ChannelLayerNorm(4)
    child = native.norm
    hook = lambda *args: None
    if kind == "forward":
        handle = child.register_forward_hook(hook)
    elif kind == "forward_pre":
        handle = child.register_forward_pre_hook(hook)
    elif kind == "backward":
        handle = child.register_full_backward_hook(hook)
    else:
        handle = child.register_full_backward_pre_hook(hook)
    converted = StreamingChannelLayerNorm.from_reference(native, None)
    assert converted.norm is child
    assert converted.to_reference() is native
    assert native.norm is child and "forward" not in child.__dict__
    handle.remove()


@pytest.mark.cpu_safe
def test_custom_layer_norm_child_rejected_before_installation():
    class CustomNorm(nn.LayerNorm):
        pass

    native = ChannelLayerNorm(4)
    child = CustomNorm(4)
    native.norm = child
    with pytest.raises(TypeError, match="exact nn.LayerNorm.*subclasses"):
        StreamingChannelLayerNorm.from_reference(native, None)
    assert native.norm is child


@pytest.mark.cpu_safe
def test_instance_layer_norm_forward_override_rejected():
    """An overridden child forward cannot silently be replaced."""
    native = ChannelLayerNorm(4)
    custom_forward = lambda value: value
    native.norm.forward = custom_forward
    with pytest.raises(ValueError, match="overridden forward"):
        StreamingChannelLayerNorm.from_reference(native, None)
    assert native.norm.forward is custom_forward


@pytest.mark.cpu_safe
def test_shared_norm_child_binding_survives_each_restoration():
    first, second = ChannelLayerNorm(4), ChannelLayerNorm(4)
    child = first.norm
    second.norm = child
    one = StreamingChannelLayerNorm.from_reference(first, None)
    two = StreamingChannelLayerNorm.from_reference(second, None)
    assert one.norm is two.norm is child and child._lightstream_norm_users == 2
    assert one.to_reference() is first
    assert child._lightstream_norm_users == 1 and "forward" in child.__dict__
    assert two.to_reference() is second
    assert first.norm is second.norm is child
    assert "forward" not in child.__dict__ and "_lightstream_norm_users" not in child.__dict__
    again = StreamingChannelLayerNorm.from_reference(first, None)
    assert again.to_reference() is first and "forward" not in child.__dict__


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(7, 4), (2, 3, 5, 4)])
def test_shared_child_direct_alias_keeps_native_semantics(shape):
    from copy import deepcopy

    first, second = ChannelLayerNorm(4).double().cuda(), ChannelLayerNorm(4).double().cuda()
    second.norm = first.norm
    child = first.norm
    reference = deepcopy(child)
    one = StreamingChannelLayerNorm.from_reference(first, None)
    two = StreamingChannelLayerNorm.from_reference(second, None)
    x = torch.randn(*shape, device="cuda", dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    upstream = torch.randn_like(x)
    expected, actual = reference(x), child(y)
    expected.backward(upstream)
    actual.backward(upstream)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(y.grad, x.grad, rtol=1e-9, atol=1e-11)
    for left, right in zip(child.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-9, atol=1e-11)
    one.to_reference()
    two.to_reference()
    assert first.norm is second.norm is child and "forward" not in child.__dict__


@pytest.mark.cpu_safe
def test_shared_norm_child_engine_disable_and_enable():
    from lightstream.core.constructor import StreamingConstructor

    first, second = ChannelLayerNorm(3), ChannelLayerNorm(3)
    child = first.norm
    second.norm = child
    model = nn.Sequential(first, second).eval()
    engine = StreamingConstructor(model, 8, statistics_on_cpu=True).prepare_streaming_model()
    assert model[0].norm is model[1].norm is child
    assert child._lightstream_norm_users == 2
    engine.disable()
    assert model[0] is first and model[1] is second
    assert first.norm is second.norm is child and "forward" not in child.__dict__
    engine.enable()
    assert model[0].norm is model[1].norm is child and child._lightstream_norm_users == 2
    engine.disable()
    assert "forward" not in child.__dict__ and "_lightstream_norm_users" not in child.__dict__
