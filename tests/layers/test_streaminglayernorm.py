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
    from lightstream.core.scnn.scnn import StreamingCNN

    engine = StreamingCNN(torch.nn.Sequential(norm), (2, 3, 5, 7), normalize_on_gpu=False)
    torch.testing.assert_close(engine(image), expected, rtol=1e-10, atol=1e-11)
    engine.release_slide_state()
    engine.disable()
    torch.testing.assert_close(norm(image), expected, rtol=0, atol=0)


@pytest.mark.cpu_safe
def test_layer_norm_binding_never_toggles_normalization_payloads():
    from lightstream.core.scnn.scnn import StreamingCNN

    class NoCalls(torch.nn.Module):
        def forward(self, image):
            return self.norm(image)

    model = NoCalls()
    model.norm = ChannelLayerNorm(3)
    native = model.norm
    child = native.norm
    engine = StreamingCNN(model, (1, 3, 8, 8))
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
    constructor.add_modules_to_keep([ChannelLayerNorm])
    engine = constructor.prepare_streaming_model()
    assert isinstance(model[0][0], StreamingChannelLayerNorm)
    assert isinstance(child, torch.nn.LayerNorm) and child.eps == 1e-6
    assert model[0][0].norm is child and model[0][1] is activation
    engine.disable()
    assert model[0][0] is norm and model[0][1] is activation


@pytest.mark.cpu_safe
def test_analytical_setup_preserves_batch_norm_and_channel_layer_norm():

    from lightstream.core.scnn.scnn import StreamingCNN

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

    engine = StreamingCNN(model, (1, 3, 16, 16))
    engine.disable()

    torch.testing.assert_close(model[1].weight, torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(model[1].bias, torch.tensor([0.5, 0.25, -0.5]))
    assert model[1].training is False
    torch.testing.assert_close(model[2].norm.weight, torch.tensor([1.5, 2.5, 3.5]))
    torch.testing.assert_close(model[2].norm.bias, torch.tensor([-1.0, 0.0, 1.0]))


@pytest.mark.cpu_safe
def test_streaming_plan_keeps_channel_layer_norm():

    from lightstream.core.scnn.scnn import StreamingCNN
    from lightstream.core.scnn.utils import Lost

    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False),
        ChannelLayerNorm(3),
        torch.nn.Conv2d(3, 3, kernel_size=1, bias=False),
    ).eval()

    scnn = StreamingCNN(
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
    assert norm.grad_lost == Lost(1, 1, 1, 1)
    assert norm.output_stride.tolist() == [1, 1, 1]
    scnn.restore_analytical()


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_conversion_preserves_parameters_and_metadata():
    from lightstream.core.layers import StreamingChannelLayerNorm

    module = ChannelLayerNorm(3, eps=1e-4, elementwise_affine=True).to(dtype=torch.float64)
    module.norm.weight.data.copy_(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    module.norm.bias.data.copy_(torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64))
    module.norm.weight.requires_grad = False
    module.norm.bias.requires_grad = True

    streaming = StreamingChannelLayerNorm.from_channel_layer_norm(module)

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

    restored = streaming.to_channel_layer_norm()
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
    streaming = StreamingChannelLayerNorm.from_channel_layer_norm(module)

    assert list(module.state_dict().keys()) == ["norm.weight", "norm.bias"]
    assert list(streaming.state_dict().keys()) == ["norm.weight", "norm.bias"]

    streaming.load_state_dict(module.state_dict())
    torch.testing.assert_close(streaming.norm.weight, module.norm.weight)
    torch.testing.assert_close(streaming.norm.bias, module.norm.bias)


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_state_dict_without_affine_matches_channel_layer_norm_keys():
    module = ChannelLayerNorm(3, eps=1e-4, elementwise_affine=False)
    streaming = StreamingChannelLayerNorm.from_channel_layer_norm(module)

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

    streaming = StreamingChannelLayerNorm.from_channel_layer_norm(module)

    _assert_channel_layer_norm_state_keys_compatible(module, streaming)
    assert set(streaming.state_dict()) == {"norm.weight", "norm.bias"}
    assert set(dict(streaming.named_parameters())) == {"norm.weight", "norm.bias"}

    assert streaming.num_channels == module.num_channels
    assert streaming.eps == module.eps
    assert streaming.elementwise_affine == module.elementwise_affine


@pytest.mark.cpu_safe
def test_streaming_channel_layer_norm_conversion_rejects_replaced_norm():
    from lightstream.core.layers import StreamingChannelLayerNorm

    module = ChannelLayerNorm(3)
    module.norm = torch.nn.Identity()

    with pytest.raises(TypeError, match="module.norm to be nn.LayerNorm"):
        StreamingChannelLayerNorm.from_channel_layer_norm(module)

@pytest.mark.cpu_safe
def test_scnn_converts_nested_channel_layer_norm_and_binds_its_replay_grid():
    from lightstream.core.scnn.scnn import StreamingCNN
    from lightstream.core.geometry import Lost

    norm = ChannelLayerNorm(3)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 3, 1, stride=2),
        torch.nn.Sequential(norm),
        torch.nn.Conv2d(3, 3, 3, padding=1),
    )
    engine = StreamingCNN(model.eval(), (1, 3, 32, 32))
    installed = model[1][0]
    assert isinstance(installed, StreamingChannelLayerNorm)
    record = next(record for record in engine.analytical_plan.geometry.calls
                  if record.target == "1.0")
    assert installed.grad_lost == Lost(*dict(record.metadata)["dependency_loss"])
    assert installed.output_stride.tolist() == [1, 2, 2]
    assert installed.norm is norm.norm


@pytest.mark.cpu_safe
def test_scnn_restores_channel_layer_norm_and_preserves_geometry():
    from lightstream.core.scnn.scnn import StreamingCNN

    norm = ChannelLayerNorm(3)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1, stride=4), norm).eval()
    engine = StreamingCNN(model, (1, 3, 24, 24))
    planned = engine.get_tile_cache()
    installed = model[1]
    assert isinstance(installed, StreamingChannelLayerNorm)
    assert installed.output_stride.tolist() == [1, 4, 4]
    engine.disable()
    assert model[1] is norm
    engine.load_tile_cache(planned)
    assert isinstance(model[1], StreamingChannelLayerNorm)
    assert model[1].grad_lost == installed.grad_lost
    assert torch.equal(model[1].output_stride, installed.output_stride)
    assert engine.get_tile_cache() == planned


@pytest.mark.cuda
def test_streaming_channel_layer_norm_matches_channel_layer_norm_forward_and_backward():
    from lightstream.core.layers import StreamingChannelLayerNorm

    torch.manual_seed(11)
    module = ChannelLayerNorm(4, eps=1e-5, elementwise_affine=True)
    streaming = StreamingChannelLayerNorm.from_channel_layer_norm(module)
    _assert_channel_layer_norm_state_keys_compatible(module, streaming)

    x = torch.randn(2, 4, 3, 5, requires_grad=True)
    x_streaming = x.detach().clone().requires_grad_(True)
    grad = torch.randn(2, 4, 3, 5)

    module(x).backward(grad)
    streaming(x_streaming).backward(grad)

    torch.testing.assert_close(
        x_streaming.grad,
        x.grad,
        atol=2e-5,
        rtol=1e-5,
        msg="input gradient differs",
    )
    reference_grads = {name: param.grad for name, param in module.named_parameters()}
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
    from lightstream.core.scnn.utils import Box, Lost, Sides

    torch.manual_seed(13)
    streaming = StreamingChannelLayerNorm(3, eps=1e-5, elementwise_affine=True)
    assert set(streaming.state_dict()) == {"norm.weight", "norm.bias"}
    streaming.grad_lost = Lost(top=1, left=1, bottom=1, right=0)
    streaming.input_loc = Box(y=0, height=4, x=0, width=5, sides=Sides(left=1, top=1, right=0, bottom=0))
    streaming.output_stride = torch.tensor([1, 1, 1])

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

    torch.manual_seed(17)
    module = ChannelLayerNorm(3, elementwise_affine=False)
    streaming = StreamingChannelLayerNorm.from_channel_layer_norm(module)

    _assert_no_channel_layer_norm_affine_keys(module)
    _assert_no_channel_layer_norm_affine_keys(streaming)
    assert set(dict(module.named_parameters())) == set()
    assert set(dict(streaming.named_parameters())) == set()

    x = torch.randn(2, 3, 4, 4, requires_grad=True)
    x_streaming = x.detach().clone().requires_grad_(True)
    grad = torch.randn(2, 3, 4, 4)

    module(x).backward(grad)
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
    callbacks, locations = bind_lifecycle(model)
    assert locations == (norm,)
    box = Box(5, 7, 3, 8, Sides(False, False, True, True))
    context = SimpleNamespace(input_box=box)
    with callbacks.pass_(None, "backward"), callbacks.tile(context):
        for layer in locations:
            layer.input_loc = box
        assert convolution.input_loc == resize.input_loc == norm.input_loc == box
        assert not hasattr(relu, "input_loc")
    for layer in (convolution, norm, resize):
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
    from lightstream.core.scnn.scnn import StreamingCNN

    return StreamingCNN(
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
def test_scnn_channel_layer_norm_forward_backward_parity():
    _assert_channel_norm_scnn_parity(elementwise_affine=True)


@pytest.mark.cuda
def test_scnn_channel_layer_norm_elementwise_affine_false_forward_backward_parity():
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
def test_scnn_pointwise_after_channel_layer_norm_shifted_overlap_gradients():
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

    from lightstream.core.scnn.scnn import StreamingCNN

    scnn = StreamingCNN(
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
                "start": (module.input_loc.y, module.input_loc.x),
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

    assert [record["start"] for record in tile_records] == tile_starts
    owned_globally = torch.zeros(image_shape, dtype=torch.bool)
    overlap_positions = 0
    replay_grad = torch.zeros_like(image)
    summed_grad_bias = torch.zeros_like(norm.norm.bias)
    summed_grad_weight = torch.zeros_like(norm.norm.weight)
    for record in tile_records:
        y, x = record["start"]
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
