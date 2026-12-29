"""Bounded real-NATTEN diagnostics for attention and two-layer replay."""

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.layers import NeighborhoodAttention2D
from lightstream.core.engine.streaming_engine import StreamingEngine as StreamingCNN
from tests.layers.test_streamingneighborhoodattention import (
    _ExplicitFP64Attention,
    _make_natten,
    _natten_diagnostic_ieee_fp32,
    natten_backend,
)


def _report(label, actual, expected):
    """Print one bounded comparison using the existing FP32 parity bounds."""
    actual, expected = actual.detach().double(), expected.detach().double()
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    difference = (actual - expected).abs()
    mismatched = (~torch.isclose(actual, expected, rtol=2e-4, atol=2e-5)).sum().item()
    flat = int(difference.argmax().item())
    indices = []
    for size in reversed(difference.shape):
        indices.append(flat % size)
        flat //= size
    index = tuple(reversed(indices))
    print(f"NATTEN_DETAIL {label}: mismatched={mismatched}/{actual.numel()}, "
          f"max_abs={difference.max().item():.9g}, index={index}, "
          f"actual={actual[index].item():.9g}, expected={expected[index].item():.9g}")


def _explicit_stages(module, image):
    """Compute undilated attention intermediates using independent FP64 math."""
    backend = module.attention
    value = image.double().permute(0, 2, 3, 1)
    batch, height, width, channels = value.shape
    kernel = module.kernel_size[0]
    heads = backend.num_heads
    depth = channels // heads
    projected = F.linear(value, backend.qkv.weight.double(), backend.qkv.bias.double())
    query, key, values = projected.reshape(batch, height, width, 3, heads, depth).unbind(3)
    y = torch.arange(height, device=image.device)
    x = torch.arange(width, device=image.device)
    offsets = torch.arange(kernel, device=image.device)
    ky = (y - kernel // 2).clamp(0, height - kernel)[:, None] + offsets
    kx = (x - kernel // 2).clamp(0, width - kernel)[:, None] + offsets
    keys = key[:, ky[:, None, :, None], kx[None, :, None, :]]
    window_values = values[:, ky[:, None, :, None], kx[None, :, None, :]]
    scores = torch.einsum("byxhd,byxijhd->byxhij", query, keys) * (depth ** -0.5)
    by = ky - y[:, None] + kernel - 1
    bx = kx - x[:, None] + kernel - 1
    bias = backend.rpb.double()[:, by[:, None, :, None], bx[None, :, None, :]]
    scores = scores + bias.permute(1, 2, 0, 3, 4)
    probabilities = scores.flatten(-2).softmax(-1).reshape_as(scores)
    weighted = torch.einsum("byxhij,byxijhd->byxhd", probabilities, window_values)
    return projected, scores.flatten(-2).permute(0, 3, 1, 2, 4), (
        probabilities.flatten(-2).permute(0, 3, 1, 2, 4)
    ), weighted.permute(0, 3, 1, 2, 4)


@pytest.mark.cuda
@pytest.mark.natten
def test_controlled_asymmetric_relative_bias(natten_backend):
    """Pin boundary and interior bias indices with independent known logits."""
    from natten.functional import na2d_qk

    query = torch.zeros(1, 1, 5, 5, 2, device="cuda")
    bias = torch.arange(25, device="cuda", dtype=torch.float32).reshape(1, 5, 5)
    logits = na2d_qk(query, query, kernel_size=3, rpb=bias)
    expected = {
        (0, 0): [12, 13, 14, 17, 18, 19, 22, 23, 24],
        (2, 2): [6, 7, 8, 11, 12, 13, 16, 17, 18],
        (4, 4): [0, 1, 2, 5, 6, 7, 10, 11, 12],
    }
    for (y, x), values in expected.items():
        torch.testing.assert_close(
            logits[0, 0, y, x], torch.tensor(values, device="cuda", dtype=logits.dtype),
            rtol=0, atol=0,
        )

    attention = _make_natten(natten_backend, channels=4, heads=1, kernel_size=3, dilation=1)
    with torch.no_grad():
        attention.qkv.weight.zero_()
        attention.qkv.bias.zero_()
        attention.qkv.weight[8:12].copy_(torch.eye(4, device="cuda"))
        attention.proj.weight.copy_(torch.eye(4, device="cuda"))
        attention.proj.bias.zero_()
        attention.rpb.copy_(bias / 20)
    module = NeighborhoodAttention2D(attention=attention)
    image = torch.arange(100, device="cuda", dtype=torch.float32).reshape(1, 4, 5, 5) / 100
    reference = _ExplicitFP64Attention(module)
    _, scores, _, _ = _explicit_stages(module, image)
    expected_logits = na2d_qk(query, query, kernel_size=3, rpb=bias / 20)
    _report("controlled.logits", expected_logits, scores)
    torch.testing.assert_close(expected_logits.double(), scores, rtol=2e-4, atol=2e-5)
    _report("controlled.output", module(image), reference(image.double()))
    torch.testing.assert_close(module(image).double(), reference(image.double()), rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
@pytest.mark.natten
def test_natten_attention_intermediate_precision(natten_backend):
    """Compare QKV, logits, weights and values under both NATTEN TF32 policies."""
    from natten.functional import na2d_av, na2d_qk

    torch.manual_seed(1075)
    module = NeighborhoodAttention2D(
        attention=_make_natten(natten_backend, channels=8, heads=2, kernel_size=7, dilation=1)
    )
    image = torch.randn(2, 8, 20, 24, device="cuda")
    backend = module.attention
    projected_ref, scores_ref, probability_ref, weighted_ref = _explicit_stages(module, image)
    reference = _ExplicitFP64Attention(module)
    initial_tf32 = natten_backend.is_tf32_in_gemm_na_enabled()
    print(f"NATTEN_DETAIL backend: gemm={natten_backend.is_gemm_na_enabled()}, "
          f"tf32_gemm={initial_tf32}, fused_na={natten_backend.is_fused_na_enabled()}, "
          f"fna={natten_backend.is_fna_enabled()}")
    try:
        for policy in ("current", "natten_tf32_off"):
            if policy == "natten_tf32_off":
                natten_backend.use_tf32_in_gemm_na(False)
            value = image.permute(0, 2, 3, 1).contiguous()
            projected = backend.qkv(value)
            qkv = projected.reshape(2, 20, 24, 3, 2, 4).permute(3, 0, 4, 1, 2, 5)
            query, key, values = qkv.unbind(0)
            logits = na2d_qk(query * backend.scale, key, kernel_size=7, rpb=backend.rpb)
            probability = logits.softmax(-1)
            weighted = na2d_av(probability, values, kernel_size=7)
            assembled = backend.proj(weighted.permute(0, 2, 3, 1, 4).reshape(2, 20, 24, 8))
            direct = module(image)
            for name, actual, expected in (
                ("qkv", projected, projected_ref), ("logits", logits, scores_ref),
                ("softmax", probability, probability_ref), ("weighted", weighted, weighted_ref),
                ("module_vs_explicit_fp64", direct, reference(image.double())),
                ("module_vs_unfused", direct, assembled.permute(0, 3, 1, 2)),
            ):
                _report(f"{policy}.{name}", actual, expected)
    finally:
        natten_backend.use_tf32_in_gemm_na(initial_tf32)


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.parametrize("kernel_size", [3, 7])
def test_two_layer_same_tile_backward_contributions(natten_backend, kernel_size, monkeypatch):
    """Compare each actual replay with ordinary autograd on the identical tile."""
    torch.manual_seed(7000 + kernel_size * 110 + 1)

    def layer():
        return NeighborhoodAttention2D(attention=_make_natten(
            natten_backend, channels=8, heads=2, kernel_size=kernel_size, dilation=1
        ))

    base = nn.Sequential(layer(), layer())
    radius = kernel_size - 1
    query_shape = (5, 7)
    tile_hw = tuple(size + 2 * radius for size in query_shape)
    image_shape = [tile_hw[0] + 6, tile_hw[1] + 8]
    for axis, query_extent in enumerate(query_shape):
        while image_shape[axis] % query_extent == 0:
            image_shape[axis] += 1
    engine = StreamingCNN(
        copy.deepcopy(base), tile_shape=(1, 8, *tile_hw),
        copy_to_gpu=True, statistics_on_cpu=False,
    )
    torch.manual_seed(8000)
    image = torch.randn(1, 8, *image_shape, device="cuda", requires_grad=True)
    upstream = torch.randn_like(image)
    engine(image)
    stream_parameters = dict(engine.stream_module.named_parameters())
    manual = copy.deepcopy(base)
    manual_parameters = dict(manual.named_parameters())
    assert stream_parameters.keys() == manual_parameters.keys()
    manual_sum = {name: torch.zeros_like(parameter) for name, parameter in manual_parameters.items()}
    coverage = torch.zeros_like(upstream, dtype=torch.int32)
    original_run = engine._run_backward_tile
    tile_count = 0

    def record_tile(context, y, x, sides):
        nonlocal tile_count
        before_input = torch.zeros_like(image) if image.grad is None else image.grad.detach().clone()
        before_parameters = {
            name: torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in stream_parameters.items()
        }
        original_pair = context.heads._build_head_backward_pair
        paired = []

        def capture_pair(*args, **kwargs):
            output, gradient = original_pair(*args, **kwargs)
            assert gradient.untyped_storage().data_ptr() == upstream.untyped_storage().data_ptr()
            assert gradient.stride() == upstream.stride()
            offset = gradient.storage_offset() - upstream.storage_offset()
            query_y, query_x = divmod(offset, upstream.stride(-2))
            assert 0 <= query_y < upstream.shape[-2] and 0 <= query_x < upstream.shape[-1]
            paired.append((query_y, query_x, output.detach().clone(), gradient.detach().clone()))
            return output, gradient

        context.heads._build_head_backward_pair = capture_pair
        try:
            original_run(context, y, x, sides)
        finally:
            context.heads._build_head_backward_pair = original_pair
        assert len(paired) == 1
        query_y, query_x, streamed_output, owned_gradient = paired[0]
        owned_height, owned_width = owned_gradient.shape[-2:]
        local_y, local_x = query_y - y, query_x - x
        assert local_y >= 0 and local_x >= 0
        assert local_y + owned_height <= tile_hw[0] and local_x + owned_width <= tile_hw[1]
        coverage[..., query_y:query_y + owned_height, query_x:query_x + owned_width] += 1
        assert torch.equal(
            owned_gradient,
            upstream[..., query_y:query_y + owned_height, query_x:query_x + owned_width],
        )

        tile = image.detach()[..., y:y + tile_hw[0], x:x + tile_hw[1]].clone().requires_grad_(True)
        manual_output = manual(tile)[
            ..., local_y:local_y + owned_height, local_x:local_x + owned_width
        ]
        gradients = torch.autograd.grad(
            manual_output, (tile, *manual_parameters.values()), owned_gradient
        )
        current_input = torch.zeros_like(image) if image.grad is None else image.grad.detach()
        actual_input = current_input[..., y:y + tile_hw[0], x:x + tile_hw[1]] - (
            before_input[..., y:y + tile_hw[0], x:x + tile_hw[1]]
        )
        tag = f"tile=({y},{x}),queries=({query_y},{query_x},{owned_height},{owned_width})"
        _report(f"{tag}.output", streamed_output, manual_output)
        _report(f"{tag}.input_increment", actual_input, gradients[0])
        for (name, _), expected in zip(manual_parameters.items(), gradients[1:]):
            actual = stream_parameters[name].grad.detach() - before_parameters[name]
            _report(f"{tag}.parameter_increment.{name}", actual, expected)
            manual_sum[name] += expected
        tile_count += 1

    monkeypatch.setattr(engine, "_run_backward_tile", record_tile)
    engine.backward(image, upstream)
    assert tile_count > 1
    assert torch.all(coverage == 1), "each output query must be replayed exactly once"
    for name, parameter in stream_parameters.items():
        _report(f"summed.parameter.{name}", parameter.grad, manual_sum[name])
