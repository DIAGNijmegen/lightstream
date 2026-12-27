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
        nchw = value.permute(0, 3, 1, 2)
        local_mean = F.avg_pool2d(nchw, self.kernel_size, stride=1, padding=3)
        return (local_mean * self.scale[None, :, None, None]).permute(0, 2, 3, 1)


class _AttentionResidual(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = NeighborhoodAttention2D(attention=_LocalMeanAttention(channels))
        self.merge = StreamingMerge("add")

    def forward(self, value):
        return self.merge(value, self.attention(value))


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

    full_output = full_module(full_input)
    full_output.backward(upstream)
    streamed_output = streaming(streamed_input)
    streaming.backward(streamed_input, upstream)

    def input_error(message):
        actual, expected = streamed_input.grad, full_input.grad
        if actual is None or expected is None:
            return f"Residual input gradient missing: {message}"
        excess = (actual - expected).abs() - (2e-5 + 2e-4 * expected.abs())
        channel, pixel = divmod(int(excess.argmax()), 16 * 19)
        y, x = divmod(pixel, 19)
        index = (0, channel, y, x)
        _, adjoint, _ = _residual_adjoint(full_input, upstream, full_module.attention.attention.scale)
        return (
            f"Input gradient at {index}, ownership seams y=8 x=10, shifted query x=9: "
            f"tiled={actual[index].item()}, full={expected[index].item()}, "
            f"identity={upstream[index].item()}, FP64 adjoint={adjoint[index].item()}\n{message}"
        )

    def scale_error(message):
        _, _, terms = _residual_adjoint(full_input, upstream, full_module.attention.attention.scale)
        axes = (0, 2, 3)
        return (
            f"Scale gradient at seams y=8 x=10: "
            f"tiled={streaming.stream_module.attention.attention.scale.grad}, "
            f"full={full_module.attention.attention.scale.grad}, "
            f"FP64 sum={terms.sum(axes)}, sum of magnitudes={terms.abs().sum(axes)}, "
            f"shared query column 9={terms[..., 9].sum((0, 2))}\n{message}"
        )

    torch.testing.assert_close(
        streamed_input.grad, full_input.grad, rtol=2e-4, atol=2e-5, msg=input_error,
    )
    torch.testing.assert_close(
        streaming.stream_module.attention.attention.scale.grad,
        full_module.attention.attention.scale.grad,
        rtol=2e-4,
        atol=2e-5,
        msg=scale_error,
    )
    torch.testing.assert_close(streamed_output, full_output.detach(), rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
def test_attention_residual_replay_matches_fp64_window_adjoint():
    """Check all owned queries and overlapping input contributions without a backend."""
    torch.manual_seed(20260920)
    image = torch.randn(1, 3, 16, 19, dtype=torch.float64, device="cuda")
    upstream = torch.randn_like(image)
    # The second shape shifts the terminal tile on both axes to (4, 5).
    for tile in ((11, 13), (12, 14)):
        module = _AttentionResidual(3).double()
        scale = module.attention.attention.scale
        expected, input_gradient, terms = _residual_adjoint(image, upstream, scale)
        streaming = StreamingCNN(
            module, tile_shape=(1, 3, *tile), copy_to_gpu=True, statistics_on_cpu=False,
        )
        source = image.clone().requires_grad_()
        actual = streaming(source)
        streaming.backward(source, upstream)
        for label, observed, reference in (
            ("output", actual, expected),
            ("input gradient", source.grad, input_gradient),
            ("scale gradient", scale.grad, terms.sum((0, 2, 3))),
        ):
            torch.testing.assert_close(
                observed, reference, rtol=1e-9, atol=1e-11,
                msg=lambda error, name=label, size=tile: f"{name}, tile={size}\n{error}",
            )
