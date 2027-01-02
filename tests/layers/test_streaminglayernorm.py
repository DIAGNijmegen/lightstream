from copy import deepcopy

import pytest
import torch

from lightstream.core.layers import ChannelLayerNorm, StreamingChannelLayerNorm
from lightstream.core.layers import ChannelLayerNorm as ImportedChannelLayerNorm


def _channel_layer_norm_affine_keys(module: torch.nn.Module) -> set[str]:
    return {key for key in module.state_dict() if key.endswith(("norm.weight", "norm.bias"))}


def _assert_channel_layer_norm_state_keys_compatible(
    original: torch.nn.Module, converted: torch.nn.Module, *, prefix: str = ""
) -> None:
    expected_keys = {f"{prefix}norm.weight", f"{prefix}norm.bias"}
    assert _channel_layer_norm_affine_keys(original) == expected_keys
    assert _channel_layer_norm_affine_keys(converted) == expected_keys


def _assert_no_channel_layer_norm_affine_keys(module: torch.nn.Module) -> None:
    assert _channel_layer_norm_affine_keys(module) == set()


@pytest.mark.cuda
def test_channel_layer_norm_matches_nhwc_layer_norm():
    torch.manual_seed(7)
    module = ChannelLayerNorm(3, eps=1e-6, elementwise_affine=True)
    reference = torch.nn.LayerNorm(3, eps=1e-6, elementwise_affine=True)
    reference.load_state_dict(module.norm.state_dict())

    x = torch.randn(2, 3, 5, 7)
    expected = reference(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    torch.testing.assert_close(module(x), expected)


@pytest.mark.cuda
def test_channel_layer_norm_still_normalizes_during_symbolic_installation():
    torch.manual_seed(8)
    norm = ChannelLayerNorm(3, eps=1e-6, elementwise_affine=True).double().eval()
    image = torch.randn(2, 3, 5, 7, dtype=torch.float64)
    expected = norm(image)
    assert not torch.allclose(expected, image)
    from lightstream.core.engine.streaming_engine import StreamingEngine

    engine = StreamingEngine(torch.nn.Sequential(norm), (2, 3, 5, 7), normalize_on_gpu=False)
    torch.testing.assert_close(engine(image), expected, rtol=1e-10, atol=1e-11)
    engine.release_slide_state()
    engine.disable()
    torch.testing.assert_close(norm(image), expected, rtol=0, atol=0)


@pytest.mark.cpu_safe
def test_layer_norm_binding_never_toggles_normalization_payloads():
    from lightstream.core.engine.streaming_engine import StreamingEngine

    class NoCalls(torch.nn.Module):
        def forward(self, image):
            return self.norm(image)

    model = NoCalls()
    model.norm = ChannelLayerNorm(3)
    native = model.norm
    child = native.norm
    engine = StreamingEngine(model, (1, 3, 8, 8))
    assert isinstance(model.norm, StreamingChannelLayerNorm)
    assert native.norm is child
    engine.disable()
    assert model.norm is native
    assert native.norm is child


@pytest.mark.cuda
def test_channel_layer_norm_rejects_non_4d_input():
    module = ChannelLayerNorm(3)

    with pytest.raises(ValueError, match="expects 4D NCHW input"):
        module(torch.randn(2, 3, 5))


@pytest.mark.cuda
def test_channel_layer_norm_rejects_channel_mismatch():
    module = ChannelLayerNorm(3)

    with pytest.raises(ValueError, match="expected 3 channels"):
        module(torch.randn(2, 4, 5, 7))


@pytest.mark.cpu_safe
def test_channel_layer_norm_is_public_from_layers_package():
    assert ImportedChannelLayerNorm is ChannelLayerNorm
    assert StreamingChannelLayerNorm.__name__ == "StreamingChannelLayerNorm"


@pytest.mark.cpu_safe
def test_constructor_resolves_channel_norm_separately_from_plain_layer_norm():
    from lightstream.core.defaults import production_registry

    registry = production_registry()
    assert registry.resolve_module(ChannelLayerNorm).streaming_layer is StreamingChannelLayerNorm
    assert registry.resolve_module(torch.nn.LayerNorm).streaming_layer is None


@pytest.mark.cpu_safe
def test_registered_channel_norm_owns_children_and_preserves_siblings():
    from lightstream.core.constructor import StreamingConstructor

    model = torch.nn.Sequential(torch.nn.Sequential(ChannelLayerNorm(3, eps=1e-6), torch.nn.ReLU()))
    norm, activation = model[0]
    child = norm.norm
    constructor = StreamingConstructor(model, tile_size=32, verbose=False)
    engine = constructor.prepare_streaming_model()
    assert isinstance(model[0][0], StreamingChannelLayerNorm)
    assert isinstance(child, torch.nn.LayerNorm) and child.eps == 1e-6
    assert model[0][0].norm is child and model[0][1] is activation
    engine.disable()
    assert model[0][0] is norm and model[0][1] is activation


@pytest.mark.cpu_safe
def test_analytical_setup_preserves_batch_norm_and_channel_layer_norm():

    from lightstream.core.engine.streaming_engine import StreamingEngine

    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False),
        torch.nn.BatchNorm2d(3),
        ChannelLayerNorm(3),
    ).eval()
    with torch.no_grad():
        model[1].weight.copy_(torch.tensor([2.0, 3.0, 4.0]))
        model[1].bias.copy_(torch.tensor([0.5, 0.25, -0.5]))
        model[2].norm.weight.copy_(torch.tensor([1.5, 2.5, 3.5]))
        model[2].norm.bias.copy_(torch.tensor([-1.0, 0.0, 1.0]))

    engine = StreamingEngine(model, (1, 3, 16, 16))
    engine.disable()

    torch.testing.assert_close(model[1].weight, torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(model[1].bias, torch.tensor([0.5, 0.25, -0.5]))
    assert model[1].training is False
    torch.testing.assert_close(model[2].norm.weight, torch.tensor([1.5, 2.5, 3.5]))
    torch.testing.assert_close(model[2].norm.bias, torch.tensor([-1.0, 0.0, 1.0]))


@pytest.mark.cpu_safe
def test_streaming_plan_keeps_channel_layer_norm():

    from lightstream.core.engine.streaming_engine import StreamingEngine
    from lightstream.core.geometry import Lost

    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False),
        ChannelLayerNorm(3),
        torch.nn.Conv2d(3, 3, kernel_size=1, bias=False),
    ).eval()

    scnn = StreamingEngine(
        model,
        tile_shape=(1, 3, 6, 6),
        verbose=False,
        deterministic=True,
        copy_to_gpu=False,
        statistics_on_cpu=True,
        normalize_on_gpu=False,
    )

    norm = scnn.stream_module[1]
    grid, = scnn.analytical_plan.geometry.output_grids
    assert grid.stride == (1, 1)
    assert grid.lost == Lost(1, 1, 1, 1)
    assert isinstance(norm, StreamingChannelLayerNorm)
    scnn.restore_analytical()


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_conversion_preserves_parameters_and_metadata():
    from lightstream.core.layers import StreamingChannelLayerNorm

    module = ChannelLayerNorm(3, eps=1e-4, elementwise_affine=True).to(dtype=torch.float64)
    module.norm.weight.data.copy_(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    module.norm.bias.data.copy_(torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64))
    module.norm.weight.requires_grad = False
    module.norm.bias.requires_grad = True

    streaming = StreamingChannelLayerNorm.from_reference(module, None)

    _assert_channel_layer_norm_state_keys_compatible(module, streaming)
    assert set(streaming.state_dict()) == {"norm.weight", "norm.bias"}
    assert set(dict(streaming.named_parameters())) == {"norm.weight", "norm.bias"}

    assert streaming.num_channels == module.num_channels
    assert streaming.eps == module.eps
    assert streaming.elementwise_affine == module.elementwise_affine
    assert streaming.weight.dtype == module.norm.weight.dtype
    assert streaming.weight.device == module.norm.weight.device
    assert streaming.weight.requires_grad == module.norm.weight.requires_grad
    assert streaming.bias.requires_grad == module.norm.bias.requires_grad
    assert list(streaming.named_parameters()) == [("norm.weight", streaming.norm.weight), ("norm.bias", streaming.norm.bias)]
    torch.testing.assert_close(streaming.norm.weight, module.norm.weight)
    torch.testing.assert_close(streaming.norm.bias, module.norm.bias)

    restored = streaming.to_reference()
    _assert_channel_layer_norm_state_keys_compatible(module, restored)
    assert restored.num_channels == module.num_channels
    assert restored.eps == module.eps
    assert restored.elementwise_affine == module.elementwise_affine
    assert restored.norm.eps == module.eps
    assert restored.norm.elementwise_affine == module.elementwise_affine
    assert restored.norm.weight.requires_grad == module.norm.weight.requires_grad
    assert restored.norm.bias.requires_grad == module.norm.bias.requires_grad
    torch.testing.assert_close(restored.norm.weight, module.norm.weight)
    torch.testing.assert_close(restored.norm.bias, module.norm.bias)


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_state_dict_matches_channel_layer_norm_keys():
    module = ChannelLayerNorm(3, eps=1e-4, elementwise_affine=True)
    streaming = StreamingChannelLayerNorm.from_reference(module, None)

    assert list(module.state_dict().keys()) == ["norm.weight", "norm.bias"]
    assert list(streaming.state_dict().keys()) == ["norm.weight", "norm.bias"]

    streaming.load_state_dict(module.state_dict())
    torch.testing.assert_close(streaming.norm.weight, module.norm.weight)
    torch.testing.assert_close(streaming.norm.bias, module.norm.bias)


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_state_dict_without_affine_matches_channel_layer_norm_keys():
    module = ChannelLayerNorm(3, eps=1e-4, elementwise_affine=False)
    streaming = StreamingChannelLayerNorm.from_reference(module, None)

    assert list(module.state_dict().keys()) == []
    assert list(streaming.state_dict().keys()) == []
    streaming.load_state_dict(module.state_dict())


@pytest.mark.cpu_safe
def test_channel_layer_norm_stores_constructor_metadata():
    module = ChannelLayerNorm(5, eps=1e-3, elementwise_affine=False)

    assert module.num_channels == 5
    assert module.eps == 1e-3
    assert module.elementwise_affine is False


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_conversion_uses_channel_layer_norm_metadata():
    from lightstream.core.layers import StreamingChannelLayerNorm

    module = ChannelLayerNorm(3, eps=1e-4, elementwise_affine=True)
    module.norm = torch.nn.LayerNorm(3, eps=1e-2, elementwise_affine=True)

    streaming = StreamingChannelLayerNorm.from_reference(module, None)

    _assert_channel_layer_norm_state_keys_compatible(module, streaming)
    assert set(streaming.state_dict()) == {"norm.weight", "norm.bias"}
    assert set(dict(streaming.named_parameters())) == {"norm.weight", "norm.bias"}

    assert streaming.num_channels == module.num_channels
    assert streaming.eps == module.norm.eps
    assert streaming.elementwise_affine == module.norm.elementwise_affine


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_conversion_rejects_replaced_norm():
    from lightstream.core.layers import StreamingChannelLayerNorm

    module = ChannelLayerNorm(3)
    module.norm = torch.nn.Identity()

    with pytest.raises(TypeError, match="exact nn.LayerNorm child"):
        StreamingChannelLayerNorm.from_reference(module, None)

@pytest.mark.cpu_safe
def test_streaming_engine_converts_nested_channel_layer_norm_and_binds_its_replay_grid():
    from lightstream.core.engine.streaming_engine import StreamingEngine
    from lightstream.core.geometry import Lost

    norm = ChannelLayerNorm(3)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, 1, stride=2),
        torch.nn.Sequential(norm),
        torch.nn.Conv2d(3, 3, 3, padding=1),
    )
    engine = StreamingEngine(model.eval(), (1, 3, 32, 32))
    installed = model[1][0]
    assert isinstance(installed, StreamingChannelLayerNorm)
    record = next(record for record in engine.analytical_plan.geometry.calls
                  if record.target == "1.0")
    assert record.output.stride == (2, 2)
    assert installed.norm is norm.norm


@pytest.mark.cpu_safe
def test_streaming_engine_restores_channel_layer_norm_and_preserves_geometry():
    from lightstream.core.engine.streaming_engine import StreamingEngine

    norm = ChannelLayerNorm(3)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1, stride=4), norm).eval()
    engine = StreamingEngine(model, (1, 3, 24, 24))
    planned = engine.get_tile_cache()
    installed = model[1]
    assert isinstance(installed, StreamingChannelLayerNorm)
    engine.disable()
    assert model[1] is norm
    engine.load_tile_cache(planned)
    assert isinstance(model[1], StreamingChannelLayerNorm)
    assert engine.get_tile_cache() == planned


@pytest.mark.cuda
def test_streaming_channel_layer_norm_matches_channel_layer_norm_forward_and_backward():
    from lightstream.core.layers import StreamingChannelLayerNorm

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for the native and streaming normalization")
    torch.manual_seed(11)
    module = ChannelLayerNorm(4, eps=1e-5, elementwise_affine=True).cuda()
    reference = deepcopy(module)
    streaming = StreamingChannelLayerNorm.from_reference(module, None)
    _assert_channel_layer_norm_state_keys_compatible(module, streaming)

    x = torch.randn(2, 4, 3, 5, device="cuda", requires_grad=True)
    x_streaming = x.detach().clone().requires_grad_(True)
    grad = torch.randn(2, 4, 3, 5, device="cuda")

    reference(x).backward(grad)
    streaming(x_streaming).backward(grad)

    torch.testing.assert_close(
        x_streaming.grad,
        x.grad,
        atol=2e-5,
        rtol=1e-5,
        msg="input gradient differs",
    )
    reference_grads = {name: param.grad for name, param in reference.named_parameters()}
    streaming_grads = {name: param.grad for name, param in streaming.named_parameters()}
    assert streaming_grads.keys() == reference_grads.keys() == {"norm.weight", "norm.bias"}
    torch.testing.assert_close(
        streaming_grads["norm.weight"],
        reference_grads["norm.weight"],
        msg="weight gradient differs",
    )
    torch.testing.assert_close(
        streaming_grads["norm.bias"],
        reference_grads["norm.bias"],
        msg="bias gradient differs",
    )


@pytest.mark.cuda
def test_streaming_channel_layer_norm_affine_grads_include_all_upstream_contributions():
    from lightstream.core.layers import StreamingChannelLayerNorm
    from lightstream.core.geometry import Box, Lost, Sides

    torch.manual_seed(13)
    streaming = StreamingChannelLayerNorm(3, eps=1e-5, elementwise_affine=True)
    assert set(streaming.state_dict()) == {"norm.weight", "norm.bias"}

    x = torch.randn(2, 3, 4, 5, requires_grad=True)
    grad = torch.randn(2, 3, 4, 5)
    streaming(x).backward(grad)

    with torch.no_grad():
        centered = x - x.mean(dim=1, keepdim=True)
        x_hat = centered * torch.rsqrt(centered.pow(2).mean(dim=1, keepdim=True) + streaming.eps)
        expected_grad_weight = (grad * x_hat).sum(dim=(0, 2, 3))
        expected_grad_bias = grad.sum(dim=(0, 2, 3))

    torch.testing.assert_close(streaming.norm.weight.grad, expected_grad_weight)
    torch.testing.assert_close(streaming.norm.bias.grad, expected_grad_bias)


@pytest.mark.cuda
def test_streaming_channel_layer_norm_without_affine_backpropagates_input():
    from lightstream.core.layers import StreamingChannelLayerNorm

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for the native and streaming normalization")
    torch.manual_seed(17)
    module = ChannelLayerNorm(3, elementwise_affine=False).cuda()
    reference = deepcopy(module)
    streaming = StreamingChannelLayerNorm.from_reference(module, None)

    _assert_no_channel_layer_norm_affine_keys(module)
    _assert_no_channel_layer_norm_affine_keys(streaming)
    assert set(dict(module.named_parameters())) == set()
    assert set(dict(streaming.named_parameters())) == set()

    x = torch.randn(2, 3, 4, 4, device="cuda", requires_grad=True)
    x_streaming = x.detach().clone().requires_grad_(True)
    grad = torch.randn(2, 3, 4, 4, device="cuda")

    reference(x).backward(grad)
    streaming(x_streaming).backward(grad)

    assert streaming.norm.weight is None
    assert streaming.norm.bias is None
    assert dict(streaming.named_parameters()) == {}
    torch.testing.assert_close(x_streaming.grad, x.grad)


@pytest.mark.cpu_safe
def test_backward_streaming_module_predicate_includes_existing_and_layer_norm_types():
    """Check observable pass and tile state for both callback protocols."""
    from types import SimpleNamespace

    from lightstream.core.engine.lifecycle import bind_lifecycle
    from lightstream.core.engine.tiled_backward import reset_replay_layer
    from lightstream.core.geometry import Box, Sides
    from lightstream.core.layers import StreamingConv2d, StreamingUpsample2d

    convolution = StreamingConv2d(3, 3, kernel_size=1)
    resize = StreamingUpsample2d(scale_factor=2.0, mode="bilinear")
    norm = StreamingChannelLayerNorm(3)
    relu = torch.nn.ReLU()
    model = torch.nn.Sequential(convolution, norm, relu, resize)
    callbacks = bind_lifecycle(model)
    assert not hasattr(norm, "input_loc")
    box = Box(5, 7, 3, 8, Sides(False, False, True, True))
    context = SimpleNamespace(input_box=box)
    with callbacks.pass_(None, "backward"), callbacks.tile(context):
        assert convolution.input_loc == resize.input_loc == box
        assert not hasattr(relu, "input_loc")
    for layer in (convolution, resize):
        reset_replay_layer(layer)
        assert layer.input_loc == Box(0, 0, 0, 0, None)


class SmallChannelLayerNormNet(torch.nn.Module):
    def __init__(self, elementwise_affine: bool = True):
        super().__init__()
        self.upstream = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=True)
        self.norm = ChannelLayerNorm(4, eps=1e-5, elementwise_affine=elementwise_affine)
        self.activation = torch.nn.GELU()
        self.downstream = torch.nn.Conv2d(4, 2, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upstream(x)
        x = self.norm(x)
        x = self.activation(x)
        return self.downstream(x)


def _make_channel_norm_scnn(model: torch.nn.Module, *, tile_size: int, saliency: bool = False):
    from lightstream.core.engine.streaming_engine import StreamingEngine

    return StreamingEngine(
        model,
        tile_shape=(1, 3, tile_size, tile_size),
        verbose=False,
        deterministic=True,
        saliency=saliency,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
    )


def _assert_channel_norm_scnn_parity(elementwise_affine: bool):
    torch.manual_seed(202)
    model = SmallChannelLayerNormNet(elementwise_affine=elementwise_affine).eval()
    reference = SmallChannelLayerNormNet(elementwise_affine=elementwise_affine).eval()
    reference.load_state_dict(model.state_dict())

    # Odd image dimensions with this tile size make the SCNN pass use overlapping
    # tiles, exercising output-query ownership and dependency-gradient accumulation.
    image = torch.randn(1, 3, 13, 11)
    upstream_grad = torch.randn(1, 2, 13, 11)

    ref_image = image.detach().clone().requires_grad_(True)
    ref_output = reference(ref_image)
    torch.autograd.backward(ref_output, upstream_grad)

    scnn = _make_channel_norm_scnn(model, tile_size=8)
    assert isinstance(scnn.stream_module.norm, StreamingChannelLayerNorm)
    if elementwise_affine:
        _assert_channel_layer_norm_state_keys_compatible(reference, scnn.stream_module, prefix="norm.")
    else:
        _assert_no_channel_layer_norm_affine_keys(reference)
        _assert_no_channel_layer_norm_affine_keys(scnn.stream_module)

    assert scnn.stream_module.norm.elementwise_affine is elementwise_affine

    stream_output = scnn.forward(image.detach().clone())
    assert len(scnn._forward_state.tiles) > 1
    assert any(y > 0 for y, _, _ in scnn._forward_state.tiles)
    assert any(x > 0 for _, x, _ in scnn._forward_state.tiles)
    torch.testing.assert_close(stream_output, ref_output.detach(), atol=1e-5, rtol=1e-4)

    stream_image = image.detach().clone().requires_grad_(True)
    scnn.backward(stream_image, upstream_grad.detach().clone())

    stream_module = scnn.stream_module
    reference_grads = {name: param.grad for name, param in reference.named_parameters()}
    streaming_grads = {name: param.grad for name, param in stream_module.named_parameters()}
    assert streaming_grads.keys() == reference_grads.keys()

    def assert_parameter_grad_matches(name: str) -> None:
        torch.testing.assert_close(
            streaming_grads[name], reference_grads[name], atol=1e-5, rtol=1e-4, msg=name
        )

    assert_parameter_grad_matches("upstream.weight")
    assert_parameter_grad_matches("upstream.bias")

    if elementwise_affine:
        assert_parameter_grad_matches("norm.norm.weight")
        assert_parameter_grad_matches("norm.norm.bias")

    assert_parameter_grad_matches("downstream.weight")
    assert_parameter_grad_matches("downstream.bias")

    torch.testing.assert_close(
        stream_image.grad, ref_image.grad, atol=1e-5, rtol=1e-4, msg="model input gradient"
    )

    if elementwise_affine:
        assert {"norm.norm.weight", "norm.norm.bias"}.issubset(streaming_grads)
    else:
        assert stream_module.norm.weight is None
        assert stream_module.norm.bias is None
        assert "norm.norm.weight" not in streaming_grads
        assert "norm.norm.bias" not in streaming_grads
        _assert_no_channel_layer_norm_affine_keys(reference)
        _assert_no_channel_layer_norm_affine_keys(stream_module)


@pytest.mark.cuda
def test_streaming_engine_channel_layer_norm_forward_backward_parity():
    _assert_channel_norm_scnn_parity(elementwise_affine=True)


@pytest.mark.cuda
def test_streaming_engine_channel_layer_norm_elementwise_affine_false_forward_backward_parity():
    _assert_channel_norm_scnn_parity(elementwise_affine=False)


@pytest.fixture
def _shifted_norm_ieee_fp32(monkeypatch):
    """Use IEEE FP32 for the full and tiled 1x1 gradient paths in this case."""
    # cuDNN can choose different input-gradient kernels for a full image and
    # a shifted tile. Control both backends without altering the test's dtype.
    convolution = getattr(torch.backends.cudnn, "conv", None)
    with monkeypatch.context() as policy:
        if hasattr(convolution, "fp32_precision"):
            policy.setattr(convolution, "fp32_precision", "ieee")
            policy.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
            yield
        else:
            # torch 2.0+ also distinguishes high from medium. Saving only the
            # old matmul TF32 boolean would lose that distinction on restore.
            precision = torch.get_float32_matmul_precision()
            policy.setattr(torch.backends.cudnn, "allow_tf32", False)
            try:
                torch.set_float32_matmul_precision("highest")
                yield
            finally:
                torch.set_float32_matmul_precision(precision)


def _shifted_norm_precision():
    """Report the active controls using the API family selected by the fixture."""
    convolution = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(convolution, "fp32_precision"):
        return (
            f"cuDNN conv FP32={convolution.fp32_precision}, "
            f"matmul FP32={torch.backends.cuda.matmul.fp32_precision}"
        )
    return (
        f"cuDNN TF32 allowed={torch.backends.cudnn.allow_tf32}, "
        f"matmul TF32 allowed={torch.backends.cuda.matmul.allow_tf32}"
    )


def _shifted_norm_diagnostics(reference, image, upstream, native_grad, replay_grad, actual):
    """Separate pointwise transport, normalization and summation on the failing fixture."""
    # The Jacobian of the following 1x1 convolution is W at every pixel.
    # Computing W^T g explicitly in double avoids choosing another cuDNN kernel.
    weights = reference[1].weight.detach().double()
    direct = (upstream.double().unsqueeze(2) * weights.unsqueeze(0)).sum(dim=1)
    norm = reference[0].norm

    def native_scale_gradient(source, grad):
        # Fresh scale and detached input keep this probe out of both models' .grad.
        scale = norm.weight.detach().to(source.dtype).clone().requires_grad_()
        output = torch.nn.functional.layer_norm(
            source.detach().movedim(1, -1), norm.normalized_shape, scale, None, norm.eps
        )
        return torch.autograd.grad(output, scale, grad.movedim(1, -1))[0]

    oracle = native_scale_gradient(image.double(), direct)
    same_upstream = native_scale_gradient(image.double(), replay_grad.double())
    full_upstream = native_scale_gradient(image.double(), native_grad.double())
    native_replay = native_scale_gradient(image, replay_grad)
    discrepancy = (actual - norm.weight.grad).abs()
    allowance = 1e-5 + 1e-4 * norm.weight.grad.abs()
    channel = int((discrepancy / allowance).argmax())
    lines = [
        _shifted_norm_precision(),
        f"worst normalized scale error on channel {channel}: "
        f"abs={discrepancy[channel].item():.9g}, allowed={allowance[channel].item():.9g}",
        f"scale gradients by channel: native={norm.weight.grad.tolist()}, "
        f"streamed={actual.tolist()}, native FP32 on replay={native_replay.tolist()}",
        f"native FP64 on direct W^T g={oracle.tolist()}, "
        f"on full upstream={full_upstream.tolist()}, on replay={same_upstream.tolist()}",
    ]
    for label, grad in (("native", native_grad), ("replay", replay_grad)):
        error = (grad.double() - direct).abs()
        index = int(error.argmax())
        lines.append(
            f"{label} norm upstream vs direct: max abs={error.max().item():.9g} "
            f"at flat NCHW index {index}, signed terms="
            f"{grad.flatten()[index].item():.9g} vs {direct.flatten()[index].item():.9g}"
        )
    return "\n".join(lines)


@pytest.mark.cuda
@pytest.mark.usefixtures("_shifted_norm_ieee_fp32")
def test_streaming_engine_pointwise_after_channel_layer_norm_shifted_overlap_gradients():
    """Pointwise replay gives non-owned overlap positions zero upstream gradient."""
    torch.manual_seed(303)
    channels, output_channels = 4, 3
    image_shape = (13, 14)
    tile_shape = (8, 9)

    model = torch.nn.Sequential(
        ChannelLayerNorm(channels, eps=1e-5, elementwise_affine=True),
        torch.nn.Conv2d(channels, output_channels, kernel_size=1, bias=True),
    ).eval()
    reference = torch.nn.Sequential(
        ChannelLayerNorm(channels, eps=1e-5, elementwise_affine=True),
        torch.nn.Conv2d(channels, output_channels, kernel_size=1, bias=True),
    ).eval()
    reference.load_state_dict(model.state_dict())

    model_weight = model[0].norm.weight
    image = torch.randn(1, channels, *image_shape)
    upstream = torch.randn(1, output_channels, *image_shape)
    reference_image = image.detach().clone().requires_grad_(True)
    # Retain exactly the gradient that the untiled convolution sends to the
    # native LayerNorm. A second convolution could select a different kernel.
    native_features = []

    def retain_features(module, inputs, output):
        output.retain_grad()
        native_features.append(output)

    handle = reference[0].register_forward_hook(retain_features)
    try:
        reference_output = reference(reference_image)
    finally:
        handle.remove()
    reference_output.backward(upstream)
    (native_output,) = native_features
    assert native_output.grad is not None

    from lightstream.core.engine.streaming_engine import StreamingEngine

    scnn = StreamingEngine(
        model,
        tile_shape=(1, channels, *tile_shape),
        verbose=False,
        deterministic=True,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
    )
    streaming_output = scnn.forward(image.detach().clone())
    torch.testing.assert_close(streaming_output, reference_output.detach())

    tile_starts = [(y, x) for y, x, _ in scnn._forward_state.tiles]
    assert tile_starts == [(0, 0), (0, 5), (5, 0), (5, 5)]
    assert tile_starts[-1][0] < tile_starts[-2][0] + tile_shape[0]
    assert tile_starts[-1][1] < tile_starts[1][1] + tile_shape[1]

    # Capture the input and the *actual* upstream gradient seen by LayerNorm in
    # each replay. With only a pointwise operation after it, an output belongs
    # to exactly one tile and no owned output can depend on a neighboring
    # position. Thus shifted-tile overlap positions must receive zero here.
    norm = scnn.stream_module[0]
    assert norm.norm.weight is model_weight
    assert norm.norm.weight is not reference[0].norm.weight
    assert norm.norm.weight.grad is None
    tile_records = []

    def save_norm_input(module, inputs, output):
        del output
        tile_records.append(
            {
                "input": inputs[0].detach().clone(),
            }
        )

    def save_norm_grad(module, grad_input, grad_output):
        del module, grad_input
        tile_records[-1]["grad_output"] = grad_output[0].detach().clone()

    forward_handle = norm.register_forward_hook(save_norm_input)
    backward_handle = norm.register_full_backward_hook(save_norm_grad)
    streaming_image = image.detach().clone().requires_grad_(True)
    scnn.backward(streaming_image, upstream.detach().clone())
    forward_handle.remove()
    backward_handle.remove()

    assert len(tile_records) == len(tile_starts)
    owned_globally = torch.zeros(image_shape, dtype=torch.bool)
    overlap_positions = 0
    replay_grad = torch.zeros_like(image)
    summed_grad_bias = torch.zeros_like(norm.norm.bias)
    summed_grad_weight = torch.zeros_like(norm.norm.weight)
    for record, (y, x) in zip(tile_records, tile_starts):
        tile_input = record["input"]
        tile_grad = record["grad_output"]
        height, width = tile_grad.shape[-2:]
        owned = ~owned_globally[y : y + height, x : x + width]
        non_owned = ~owned
        overlap_positions += int(non_owned.sum())

        assert torch.count_nonzero(tile_grad[:, :, non_owned]) == 0
        torch.testing.assert_close(
            tile_input, image[..., y : y + height, x : x + width], rtol=0, atol=0
        )
        replay_grad[..., y : y + height, x : x + width].add_(tile_grad)
        owned_globally[y : y + height, x : x + width] = True

        centered = tile_input - tile_input.mean(dim=1, keepdim=True)
        x_hat = centered * torch.rsqrt(
            centered.square().mean(dim=1, keepdim=True) + norm.eps
        )
        summed_grad_bias += tile_grad.sum(dim=(0, 2, 3))
        summed_grad_weight += (tile_grad * x_hat).sum(dim=(0, 2, 3))

    assert overlap_positions > 0
    assert owned_globally.all()
    torch.testing.assert_close(summed_grad_weight, norm.norm.weight.grad)
    torch.testing.assert_close(summed_grad_bias, norm.norm.bias.grad)

    reference_parameters = dict(reference.named_parameters())
    streaming_parameters = dict(scnn.stream_module.named_parameters())
    assert reference_parameters.keys() == streaming_parameters.keys()
    # Keep every FP32 comparison visible even if the first scale entry fails.
    failures = []
    for name in ("0.norm.weight", "0.norm.bias", "1.weight", "1.bias", "input"):
        if name == "input":
            actual, expected = streaming_image.grad, reference_image.grad
        else:
            actual = streaming_parameters[name].grad
            expected = reference_parameters[name].grad
        assert actual is not None and expected is not None, f"missing gradient for {name}"
        try:
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        except AssertionError as mismatch:
            failures.append(f"gradient differs for {name}: {mismatch}")
    if failures:
        failures.append(
            _shifted_norm_diagnostics(
                reference, image, upstream, native_output.grad, replay_grad, norm.norm.weight.grad
            )
        )
        pytest.fail("\n".join(failures), pytrace=False)

@pytest.mark.cuda
def test_streaming_channel_layer_norm_rejects_non_4d_input():
    module = StreamingChannelLayerNorm(3)

    with pytest.raises(ValueError, match="expects 4D NCHW input"):
        module(torch.randn(2, 3, 5))


@pytest.mark.cuda
def test_streaming_channel_layer_norm_rejects_channel_mismatch():
    module = StreamingChannelLayerNorm(3)

    with pytest.raises(ValueError, match="expected 3 channels"):
        module(torch.randn(2, 4, 5, 7))


@pytest.mark.cpu_safe
def test_channel_layer_norm_copy_conversion_preserves_disabled_bias():
    """Reference installation preserves a frozen scale and an absent bias."""
    module = ChannelLayerNorm(3, eps=1e-4)
    module.norm.bias = None
    module.norm.weight.requires_grad_(False)

    streaming = StreamingChannelLayerNorm.from_reference(module, None)
    restored = streaming.to_reference()
    assert restored is module and streaming.norm is module.norm

    for candidate in (streaming, restored):
        assert candidate.norm.bias is None
        assert not candidate.norm.weight.requires_grad
        assert set(candidate.state_dict()) == {"norm.weight"}
        torch.testing.assert_close(candidate.norm.weight, module.norm.weight)


@pytest.mark.cuda
@pytest.mark.parametrize("tile,height,width", [(8, 9, 13), (8, 17, 19), (12, 25, 29)])
@pytest.mark.parametrize("affine,bias,frozen", [(False, False, False), (True, False, True), (True, True, False)])
def test_channel_norm_scale_fp64_tiled_gradients(tile, height, width, affine, bias, frozen):
    """Independent full-image gradients include repeated seam contributions."""
    from copy import deepcopy
    from lightstream.core.layers import LayerScale
    from lightstream.core.engine.streaming_engine import StreamingEngine

    torch.manual_seed(533)
    norm = ChannelLayerNorm(4, eps=1e-4, elementwise_affine=affine)
    if affine and not bias:
        norm.norm.bias = None
    if frozen:
        norm.requires_grad_(False)
    original = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1), norm,
        LayerScale((1, 4, 1, 1), 0.75), torch.nn.Conv2d(4, 2, 3, padding=1),
    ).double().cuda().eval()
    model = deepcopy(original)
    original_child = model[1]
    params = dict(model.named_parameters())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    engine = StreamingEngine(model, tile_shape=(1, 3, tile, tile), saliency=True,
                          copy_to_gpu=False, normalize_on_gpu=False, statistics_on_cpu=False)
    assert all(dict(engine.stream_module.named_parameters())[name] is p for name, p in params.items())
    assert all(any(p is item for group in optimizer.param_groups for item in group['params']) for p in params.values())
    full_input = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float64, requires_grad=True)
    tiled_input = full_input.detach().clone().requires_grad_()
    expected = original(full_input)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual = engine(tiled_input)
    assert len(engine._forward_state.tiles) > 1
    engine.backward(tiled_input, upstream.clone())
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(tiled_input.grad, full_input.grad, rtol=1e-9, atol=1e-11)
    for (name, expected_parameter), (actual_name, actual_parameter) in zip(
            original.named_parameters(), engine.stream_module.named_parameters()):
        assert name == actual_name
        assert (expected_parameter.grad is None) == (actual_parameter.grad is None)
        if expected_parameter.grad is not None:
            torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad,
                                       rtol=1e-9, atol=1e-11, msg=name)
    engine.disable()
    assert model[1] is original_child
    assert all(dict(model.named_parameters())[name] is p for name, p in params.items())


@pytest.mark.cuda
def test_child_layer_norm_hooks_survive_install_replay_and_restore():
    """The retained child dispatches its hooks in forward and backward."""
    from lightstream.core.engine.streaming_engine import StreamingEngine

    child = ChannelLayerNorm(3).double().cuda()
    calls = []
    handles = [child.norm.register_forward_pre_hook(lambda module, args: calls.append("pre")),
               child.norm.register_forward_hook(lambda module, args, output: calls.append("forward")),
               child.norm.register_full_backward_hook(lambda module, grad_input, grad_output: calls.append("backward"))]
    model = torch.nn.Sequential(child, torch.nn.Conv2d(3, 3, 3, padding=1, device="cuda", dtype=torch.float64)).eval()
    engine = StreamingEngine(model, (1, 3, 8, 8), saliency=True, copy_to_gpu=False,
                          normalize_on_gpu=False, statistics_on_cpu=False)
    image = torch.randn(1, 3, 13, 15, device="cuda", dtype=torch.float64, requires_grad=True)
    output = engine(image)
    engine.backward(image, torch.ones_like(output))
    assert all(name in calls for name in ("pre", "forward", "backward"))
    engine.disable()
    assert model[0] is child and "forward" not in child.norm.__dict__
    for handle in handles:
        handle.remove()
    assert not child.norm._forward_hooks and not child.norm._forward_pre_hooks and not child.norm._backward_hooks


@pytest.mark.cpu_safe
def test_channel_norm_child_forward_restored_after_failed_install(monkeypatch):
    """A later provider failure rolls back the child's specialized binding."""
    from lightstream.core.constructor import StreamingConstructor
    from lightstream.core.layers import StreamingConv2d

    norm = ChannelLayerNorm(3)
    model = torch.nn.Sequential(norm, torch.nn.Conv2d(3, 3, 1)).eval()
    handle = norm.norm.register_forward_hook(lambda module, args, output: None)
    def fail(cls, source, geometry):
        raise RuntimeError("injected later provider failure")
    monkeypatch.setattr(StreamingConv2d, "from_reference", classmethod(fail))
    with pytest.raises(RuntimeError, match="injected later provider failure"):
        StreamingConstructor(model, 8, statistics_on_cpu=True).prepare_streaming_model()
    assert model[0] is norm
    assert "forward" not in norm.norm.__dict__
    assert len(norm.norm._forward_hooks) == 1
    handle.remove()
    assert not norm.norm._forward_hooks


@pytest.mark.cuda
@pytest.mark.cuda_integration
@pytest.mark.parametrize("reduced_input", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_channel_norm_scale_cuda_autocast_gradients(reduced_input, dtype):
    """Compare the supported CUDA autocast mode independently of FP64."""
    from copy import deepcopy
    from lightstream.core.layers import LayerScale, StreamingLayerScale

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is unavailable")
    reference = torch.nn.Sequential(ChannelLayerNorm(4), LayerScale((1, 4, 1, 1), 0.75)).cuda()
    native_norm, native_scale = deepcopy(reference[0]), deepcopy(reference[1])
    streamed = torch.nn.Sequential(StreamingChannelLayerNorm.from_reference(native_norm, None),
                                   StreamingLayerScale.from_reference(native_scale, None))
    input_dtype = dtype if reduced_input else torch.float32
    image = torch.randn(2, 4, 9, 11, device="cuda", dtype=input_dtype, requires_grad=True)
    tiled_input = image.detach().clone().requires_grad_()
    with torch.autocast(device_type="cuda", dtype=dtype):
        expected = reference(image)
        actual = streamed(tiled_input)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual.backward(upstream)
    tolerance = 0.03 if dtype == torch.bfloat16 else 0.005
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(tiled_input.grad, image.grad, rtol=tolerance, atol=tolerance)
    for (name, left), (other_name, right) in zip(reference.named_parameters(), streamed.named_parameters()):
        assert name == other_name and left.grad is not None and right.grad is not None
        torch.testing.assert_close(right.grad, left.grad, rtol=tolerance, atol=tolerance, msg=name)


class _TrailingChannelNormNet(torch.nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.norm = torch.nn.LayerNorm(normalized_shape, eps=1e-4)
        self.spatial = torch.nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, image):
        value = self.norm(image.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.spatial(value)


@pytest.mark.cpu_safe
def test_spatial_layer_norm_is_rejected_before_installation():
    """An NHWC spatial reduction must fail before model replacement."""
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
    from lightstream.core.constructor import StreamingConstructor

    model = _TrailingChannelNormNet((8, 8, 3)).eval()
    norm, conv = model.norm, model.spatial
    with pytest.raises(UnsupportedGeometryError, match="LayerNorm.*channel axis"):
        StreamingConstructor(model, 8, statistics_on_cpu=True).prepare_streaming_model()
    assert model.norm is norm and model.spatial is conv


@pytest.mark.cuda
@pytest.mark.parametrize("tile,height,width", [(8, 9, 13), (8, 17, 19), (12, 25, 29)])
def test_trailing_channel_layer_norm_fp64_tiled_gradients(tile, height, width):
    """Native NHWC LayerNorm remains equivalent across shifted tile replay."""
    from copy import deepcopy
    from lightstream.core.engine.streaming_engine import StreamingEngine

    full = _TrailingChannelNormNet(3).double().cuda().eval()
    model = deepcopy(full)
    engine = StreamingEngine(model, (1, 3, tile, tile), saliency=True, copy_to_gpu=False,
                          normalize_on_gpu=False, statistics_on_cpu=False)
    image = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float64, requires_grad=True)
    tiled = image.detach().clone().requires_grad_()
    expected = full(image)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual = engine(tiled)
    assert len(engine._forward_state.tiles) > 1
    engine.backward(tiled, upstream)
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(tiled.grad, image.grad, rtol=1e-9, atol=1e-11)
    expected_parameters = dict(full.named_parameters())
    actual_parameters = dict(model.named_parameters())
    assert expected_parameters.keys() == actual_parameters.keys()
    for name in expected_parameters:
        torch.testing.assert_close(actual_parameters[name].grad, expected_parameters[name].grad,
                                   rtol=1e-9, atol=1e-11, msg=name)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_channel_norm_small_gradients_without_autocast(dtype):
    """Reduced activations and affine parameters retain small gradients."""
    from copy import deepcopy

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is unavailable")
    torch.manual_seed(137)
    reference = ChannelLayerNorm(4).to(device="cuda", dtype=dtype)
    native = deepcopy(reference)
    streaming = StreamingChannelLayerNorm.from_reference(native, None)
    image = torch.randn(2, 4, 5, 7, device="cuda", dtype=dtype, requires_grad=True)
    tiled = image.detach().clone().requires_grad_()
    upstream = torch.randn_like(image) * 1e-4
    expected = reference(image)
    actual = streaming(tiled)
    expected.backward(upstream)
    actual.backward(upstream)
    assert reference.norm.weight.grad.dtype == streaming.norm.weight.grad.dtype == dtype
    assert torch.count_nonzero(reference.norm.weight.grad) > 0
    torch.testing.assert_close(tiled.grad, image.grad, rtol=0.03, atol=1e-7)
    for name in ("weight", "bias"):
        torch.testing.assert_close(getattr(streaming.norm, name).grad,
                                   getattr(reference.norm, name).grad,
                                   rtol=0.03, atol=1e-7, msg=name)
