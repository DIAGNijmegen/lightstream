import pytest
import torch
import torch.nn.functional as F

from lightstream.core.layers import StreamingMerge
from lightstream.core.layers.streamingneighborhoodattention import NeighborhoodAttention2D
from lightstream.core.scnn.scnn import StreamingCNN


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("mode", "expected"),
    [("add", torch.add), ("multiply", torch.mul)],
)
def test_streaming_merge_has_exact_eager_semantics(mode, expected):
    a = torch.randn(2, 3, 4, 5, requires_grad=True)
    b = torch.randn(2, 3, 4, 5, requires_grad=True)

    assert torch.equal(StreamingMerge(mode)(a, b), expected(a, b))


@pytest.mark.cuda
def test_streaming_merge_multiply_retains_pytorch_overflow_semantics():
    a = torch.full((1, 1, 2, 2), 1e30)
    b = torch.full((1, 1, 2, 2), 1e30)

    result = StreamingMerge("multiply")(a, b)

    assert torch.equal(result, a * b)
    assert torch.isinf(result).all()


@pytest.mark.cuda
def test_streaming_merge_multiply_gradient_is_the_unscaled_other_spatial_operand():
    merge = StreamingMerge("multiply")
    a = torch.full((1, 1, 2, 2), 1e30, dtype=torch.float64, requires_grad=True)
    b = torch.full((1, 1, 2, 2), 2e30, dtype=torch.float64, requires_grad=True)

    result = merge(a, b)
    result.sum().backward()

    assert torch.isfinite(result).all()
    assert a.grad is not None and torch.isfinite(a.grad).all() and torch.count_nonzero(a.grad)
    assert b.grad is not None and torch.isfinite(b.grad).all() and torch.count_nonzero(b.grad)
    torch.testing.assert_close(result, a * b, rtol=0, atol=0)
    torch.testing.assert_close(a.grad, b, rtol=0, atol=0)
    torch.testing.assert_close(b.grad, a, rtol=0, atol=0)


@pytest.mark.cpu_safe
def test_streaming_merge_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        StreamingMerge("subtract")


@pytest.mark.cuda
def test_streaming_merge_requires_matching_spatial_shapes():
    with pytest.raises(ValueError, match="compatible spatial shapes"):
        StreamingMerge("add")(torch.ones(1, 2, 3, 4), torch.ones(1, 2, 4, 4))


@pytest.mark.cpu_safe
def test_streaming_constructor_preserves_merge_boundaries():
    from lightstream.core.defaults import production_registry

    registration = production_registry().resolve_module(StreamingMerge)
    assert registration is not None and registration.leaf


class _LocalMeanAttention(torch.nn.Module):
    """Small NHWC attention stand-in with the same kernel-halo contract."""

    kernel_size = (7, 7)
    dilation = (1, 1)

    def __init__(self, channels):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.linspace(0.5, 1.5, channels))

    def forward(self, value):
        # Keep the NHWC attention boundary. The owner's CUDA stack gave
        # incorrect channels-last pool gradients even without tile replay.
        nchw = value.permute(0, 3, 1, 2).contiguous()
        local_mean = F.avg_pool2d(nchw, self.kernel_size, stride=1, padding=3)
        return (local_mean * self.scale[None, :, None, None]).permute(0, 2, 3, 1)


class _AttentionResidual(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = NeighborhoodAttention2D(attention=_LocalMeanAttention(channels))
        self.merge = StreamingMerge("add")

    def forward(self, value):
        return self.merge(value, self.attention(value))


def _pool_layout_controls(image, upstream, scale, expected):
    """Isolate CUDA pooling backward from replay and output ownership.

    Both probes use the same seven-by-seven window, divisor and upstream
    values as the residual fixture. Only the storage layout changes. The
    oracle sums padded windows without using pooling or its backward kernel.
    """
    weights = scale.detach()[None, :, None, None]

    for layout, memory_format in (
        ("channels_last", torch.channels_last),
        ("contiguous", torch.contiguous_format),
    ):
        source = image.detach().contiguous(memory_format=memory_format).requires_grad_(True)
        pooled = F.avg_pool2d(source, 7, stride=1, padding=3)
        (grad,) = torch.autograd.grad(pooled, source, upstream * weights)
        yield layout, upstream + grad, expected


def _comparison_failure(label, observed, reference, rtol, atol):
    """Report each comparison so an input failure cannot hide a scale error."""
    try:
        torch.testing.assert_close(observed, reference, rtol=rtol, atol=atol)
    except AssertionError as mismatch:
        return f"{label}: {mismatch}"
    return None


def _residual_adjoint(image, upstream, scale):
    """Derive the full CUDA FP64 oracle without pooling, autograd or tile metadata."""
    def window_mean(values):
        padded = F.pad(values, (3, 3, 3, 3))
        windows = padded.unfold(2, 7, 1).unfold(3, 7, 1)
        return windows.sum(dim=(-2, -1)) / 49

    # Zero padding and a fixed divisor make the centered box filter symmetric.
    # Halos therefore add to the input VJP across both sides of each seam.
    weights = scale.detach().double()[None, :, None, None]
    local = window_mean(image.detach().double())
    gradient = upstream.double()
    return (
        image.detach().double() + weights * local,
        gradient + weights * window_mean(gradient),
        gradient * local,
    )


@pytest.mark.cuda
def test_streaming_attention_residual_shifted_tiles_match_complete_input_gradient():
    """Residual identity ownership must not discard attention halo gradients."""

    torch.manual_seed(20260920)
    channels = 3
    module = _AttentionResidual(channels)
    full_module = _AttentionResidual(channels)
    full_module.load_state_dict(module.state_dict())
    streaming = StreamingCNN(module, tile_shape=(1, channels, 11, 13), copy_to_gpu=True, statistics_on_cpu=False)

    # Origins are y=(0, 5), x=(0, 6). Only the x origin shifts from its 7-pixel
    # step. Both columns can evaluate query x=9, owned by the first.
    full_input = torch.randn(1, channels, 16, 19, requires_grad=True)
    streamed_input = full_input.detach().clone().requires_grad_(True)
    upstream = torch.randn_like(full_input)

    original_upstream = upstream.clone()
    full_output = full_module(full_input)
    full_output.backward(upstream)
    streamed_output = streaming(streamed_input)
    streaming.backward(streamed_input, upstream)

    torch.testing.assert_close(upstream, original_upstream, rtol=0, atol=0)
    torch.testing.assert_close(streamed_output, full_output.detach(), rtol=2e-4, atol=2e-5)
    scale = streaming.stream_module.attention.attention.scale
    native_scale = full_module.attention.attention.scale
    native, tiled = full_input.grad, streamed_input.grad
    _, adjoint, terms = _residual_adjoint(full_input, original_upstream, native_scale)
    gradients = (
        ("FP32 residual input", tiled, native),
        ("untiled input vs explicit windows", native, adjoint.float()),
        ("shifted input vs explicit windows", tiled, adjoint.float()),
        ("FP32 scale", scale.grad, native_scale.grad),
    )
    failures = []
    for name, actual, expected in gradients:
        difference = _comparison_failure(name, actual, expected, 2e-4, 2e-5)
        if difference:
            failures.append(difference)
    if failures:
        # Distinguish a bad native reference from the loss of an input halo.
        # Neither the crop mask nor the placement logic participates in this VJP.
        controls = _pool_layout_controls(full_input, original_upstream, native_scale, adjoint)
        for label, actual, expected in controls:
            difference = _comparison_failure(label, actual, expected.float(), 2e-4, 2e-5)
            failures.append(difference or f"{label}: matches the explicit windows")
        if native is not None and tiled is not None:
            excess = (tiled - native).abs() - (2e-5 + 2e-4 * native.abs())
            height, width = native.shape[-2:]
            channel, offset = divmod(int(excess.argmax()), height * width)
            y, x = divmod(offset, width)
            index = (0, channel, y, x)
            failures.append(
                f"Input gradient at {index}, ownership seams y=8 x=10: "
                f"tiled={tiled[index].item()}, full={native[index].item()}, "
                f"identity={original_upstream[index].item()}, FP64 adjoint={adjoint[index].item()}"
            )
        failures.append(
            f"Scale gradient: tiled={scale.grad}, full={native_scale.grad}, "
            f"FP64 sum={terms.sum((0, 2, 3))}, shared query column 9={terms[..., 9].sum((0, 2))}"
        )
        pytest.fail("\n".join(failures), pytrace=False)


@pytest.mark.cuda
def test_attention_residual_replay_matches_fp64_window_adjoint():
    """Check all owned queries and overlapping input contributions without a backend."""
    torch.manual_seed(20260920)
    image = torch.randn(1, 3, 16, 19, dtype=torch.float64, device="cuda")
    upstream = torch.randn_like(image)
    # Exercise both grids even if the first comparison fails.
    original_upstream = upstream.clone()
    failures = []
    # The second shape shifts the terminal tile on both axes to (4, 5).
    for tile in ((11, 13), (12, 14)):
        module = _AttentionResidual(3).double()
        scale = module.attention.attention.scale
        expected, input_gradient, terms = _residual_adjoint(image, original_upstream, scale)
        streaming = StreamingCNN(
            module, tile_shape=(1, 3, *tile), copy_to_gpu=True, statistics_on_cpu=False,
        )
        source = image.clone().requires_grad_()
        actual = streaming(source)
        streaming.backward(source, upstream)
        torch.testing.assert_close(upstream, original_upstream, rtol=0, atol=0)
        for label, observed, reference in (
            ("output", actual, expected),
            ("input gradient", source.grad, input_gradient),
            ("scale gradient", scale.grad, terms.sum((0, 2, 3))),
        ):
            difference = _comparison_failure(f"{label}, tile={tile}", observed, reference, 1e-9, 1e-11)
            if difference:
                failures.append(difference)
    if failures:
        controls = _pool_layout_controls(image, original_upstream, scale, input_gradient)
        for layout, adjoint, reference in controls:
            difference = _comparison_failure(layout, adjoint, reference, 1e-9, 1e-11)
            failures.append(difference or f"{layout}: matches the explicit windows")
        pytest.fail("\n".join(failures), pytrace=False)
