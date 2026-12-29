"""Independent FP64 oracles for the remaining real-NATTEN parity cases."""

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.layers import NeighborhoodAttention2D
from lightstream.core.engine.streaming_engine import StreamingEngine as StreamingCNN
from tests.layers.test_natten_differential_diagnostics import _report
from tests.layers.test_streamingneighborhoodattention import (
    _assert_spatial_regions_match,
    _manual_halo_tiles,
    _make_natten,
    _natten_diagnostic_gemm_route,
    _natten_diagnostic_disable_tf32,
    _natten_diagnostic_ieee_fp32,
    _parity_registry,
    _trace_tile_interval,
    natten_backend,
)


def _axis_windows(extent, kernel, dilation):
    """List shifted windows independently on each dilation residue class."""
    windows = []
    for query in range(extent):
        residue = query % dilation
        count = 1 + (extent - 1 - residue) // dilation
        if count < kernel:
            raise ValueError("each residue class must contain a complete window")
        first = min(max(query // dilation - kernel // 2, 0), count - kernel)
        windows.append([residue + dilation * (first + offset) for offset in range(kernel)])
    return windows


@pytest.mark.cpu_safe
def test_fp64_reference_dilated_boundary_windows():
    windows = _axis_windows(extent=7, kernel=3, dilation=2)
    assert windows[0] == [0, 2, 4]
    assert windows[1] == [1, 3, 5]
    assert windows[5] == [1, 3, 5]
    assert windows[6] == [2, 4, 6]


@pytest.mark.cuda
@pytest.mark.natten
def test_dilated_reference_relative_bias_indices(natten_backend):
    """Check every dilated bias index with zero query and asymmetric bias."""
    from natten.functional import na2d_qk

    query = torch.zeros(1, 1, 7, 8, 4, device="cuda")
    bias = torch.arange(25, device="cuda", dtype=torch.float32).reshape(1, 5, 5)
    logits = na2d_qk(query, query, kernel_size=3, dilation=2, rpb=bias)
    ky = _axis_windows(7, 3, 2)
    kx = _axis_windows(8, 3, 2)
    for y in range(7):
        for x in range(8):
            indices = [
                ((iy - y) // 2 + 2, (ix - x) // 2 + 2)
                for iy in ky[y] for ix in kx[x]
            ]
            expected = torch.stack([bias[0, iy, ix] for iy, ix in indices])
            torch.testing.assert_close(logits[0, 0, y, x], expected, rtol=0, atol=0)


class _ExplicitDilatedFP64Attention(nn.Module):
    """NATTEN-compatible attention using explicit shifted FP64 neighborhoods."""

    def __init__(self, module):
        super().__init__()
        self.attention = copy.deepcopy(module.attention).double()
        self.kernel_size = module.kernel_size
        self.dilation = module.dilation
        if self.kernel_size[0] != self.kernel_size[1] or self.dilation[0] != self.dilation[1]:
            raise ValueError("reference requires square kernels and equal dilation")

    def forward(self, image):
        value = image.permute(0, 2, 3, 1)
        batch, height, width, channels = value.shape
        kernel, dilation = self.kernel_size[0], self.dilation[0]
        heads = self.attention.num_heads
        depth = channels // heads
        qkv = F.linear(value, self.attention.qkv.weight, self.attention.qkv.bias)
        query, key, values = qkv.reshape(batch, height, width, 3, heads, depth).unbind(3)
        ky = torch.tensor(_axis_windows(height, kernel, dilation), device=image.device)
        kx = torch.tensor(_axis_windows(width, kernel, dilation), device=image.device)
        window_keys = key[:, ky[:, None, :, None], kx[None, :, None, :]]
        window_values = values[:, ky[:, None, :, None], kx[None, :, None, :]]
        scores = torch.einsum("byxhd,byxijhd->byxhij", query, window_keys) * (depth ** -0.5)
        y = torch.arange(height, device=image.device)
        x = torch.arange(width, device=image.device)
        bias_y = (ky - y[:, None]) // dilation + kernel - 1
        bias_x = (kx - x[:, None]) // dilation + kernel - 1
        bias = self.attention.rpb[
            :, bias_y[:, None, :, None], bias_x[None, :, None, :]
        ].permute(1, 2, 0, 3, 4)
        weights = (scores + bias).flatten(-2).softmax(-1).reshape_as(scores)
        weighted = torch.einsum("byxhij,byxijhd->byxhd", weights, window_values)
        output = F.linear(
            weighted.reshape(batch, height, width, channels),
            self.attention.proj.weight, self.attention.proj.bias,
        )
        return output.permute(0, 3, 1, 2).contiguous()


def _explicit_model(source):
    layers = list(source) if isinstance(source, nn.Sequential) else [source]
    converted = [_ExplicitDilatedFP64Attention(layer) for layer in layers]
    return nn.Sequential(*converted) if isinstance(source, nn.Sequential) else converted[0]


def _explicit_tiled(model, image, query_shape):
    """Tile the independent FP64 model using complete composed dependencies."""
    layers = list(model) if isinstance(model, nn.Sequential) else [model]
    rows = []
    for y in range(0, image.shape[-2], query_shape[0]):
        bottom = min(y + query_shape[0], image.shape[-2])
        y0, y1 = _trace_tile_interval(y, bottom, image.shape[-2], layers, 0)
        columns = []
        for x in range(0, image.shape[-1], query_shape[1]):
            right = min(x + query_shape[1], image.shape[-1])
            x0, x1 = _trace_tile_interval(x, right, image.shape[-1], layers, 1)
            tile = model(image[..., y0:y1, x0:x1])
            columns.append(tile[..., y-y0:bottom-y0, x-x0:right-x0])
        rows.append(torch.cat(columns, dim=-1))
    return torch.cat(rows, dim=-2)


def _differentiate(model, image, upstream, query_shape=None, *, native_manual=False):
    """Run one independent model copy and return named outputs and gradients."""
    value = image.detach().clone().requires_grad_(True)
    if query_shape is None:
        output = model(value)
    elif native_manual:
        output = _manual_halo_tiles(model, value, query_shape)
    else:
        output = _explicit_tiled(model, value, query_shape)
    parameters = dict(model.named_parameters())
    gradients = torch.autograd.grad(output, (value, *parameters.values()), upstream)
    result = {"output": output.detach(), "input": gradients[0].detach()}
    result.update({name: gradient.detach() for name, gradient in zip(parameters, gradients[1:])})
    return result


def _report_results(label, actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        _report(f"{label}.{name}", actual[name], expected[name])


def _report_route(backend):
    print(f"NATTEN_ROUTE: gemm={backend.is_gemm_na_enabled()}, "
          f"tf32_gemm={backend.is_tf32_in_gemm_na_enabled()}, "
          f"fused_na={backend.is_fused_na_enabled()}, fna={backend.is_fna_enabled()}")


def _run_reference_comparison(
    base, image, upstream, query_shape, tile_shape, registry, *, native_manual=False
):
    """Report full FP64, tiled FP64, native full and streaming comparisons."""
    reference = _differentiate(_explicit_model(base), image.double(), upstream.double())
    tiled_reference = _differentiate(
        _explicit_model(base), image.double(), upstream.double(), query_shape
    )
    native_full = _differentiate(copy.deepcopy(base), image, upstream)
    manual = (_differentiate(copy.deepcopy(base), image, upstream, query_shape, native_manual=True)
              if native_manual else None)
    engine = StreamingCNN(
        copy.deepcopy(base), tile_shape=tile_shape, registry=registry,
        copy_to_gpu=True, statistics_on_cpu=False,
    )
    stream_input = image.detach().clone().requires_grad_(True)
    stream_output = engine(stream_input)
    engine.backward(stream_input, upstream)
    streamed = {"output": stream_output.detach(), "input": stream_input.grad.detach()}
    streamed.update({name: parameter.grad.detach() for name, parameter in engine.stream_module.named_parameters()})
    _report_results("fp64_tile_vs_full", tiled_reference, reference)
    _report_results("natten_full_vs_fp64", native_full, reference)
    _report_results("stream_vs_fp64", streamed, reference)
    _report_results("stream_vs_natten_full", streamed, native_full)
    if manual is not None:
        _report_results("natten_manual_vs_fp64", manual, reference)
        _report_results("natten_manual_vs_full", manual, native_full)
    for name in reference:
        torch.testing.assert_close(tiled_reference[name], reference[name], rtol=2e-4, atol=2e-5, msg=name)
    return native_full, streamed, manual


@pytest.mark.cuda
@pytest.mark.natten
def test_dilated_single_layer_against_fp64(natten_backend):
    """Compare the failing k3-d2 case with explicit FP64 at every output."""
    _report_route(natten_backend)
    torch.manual_seed(1036)
    batch, channels, heads = 2, 8, 2
    base = NeighborhoodAttention2D(attention=_make_natten(
        natten_backend, channels, heads, kernel_size=3, dilation=2
    ))
    image = torch.randn(batch, channels, 19, 22, device="cuda")
    upstream = torch.randn_like(image)
    native, stream, manual = _run_reference_comparison(
        base, image, upstream, (7, 8), (batch, channels, 11, 12), _parity_registry(),
        native_manual=True,
    )
    _assert_spatial_regions_match(manual["output"], native["output"], (7, 8), 2, "manual output")
    _assert_spatial_regions_match(manual["input"], native["input"], (7, 8), 2, "manual input gradient")
    _assert_spatial_regions_match(stream["output"], native["output"], (7, 8), 2, "streaming output")
    _assert_spatial_regions_match(stream["input"], native["input"], (7, 8), 2, "streaming input gradient")
    for name in native:
        if name not in {"output", "input"}:
            torch.testing.assert_close(stream[name], native[name], rtol=2e-4, atol=2e-5, msg=name)


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.parametrize("kernel_size,second_dilation", [(3, 1), (7, 1), (3, 2), (7, 2)])
def test_two_layer_first_gradients_against_fp64(natten_backend, kernel_size, second_dilation):
    """Compare first-layer gradients and complete tensors with an FP64 oracle."""
    _report_route(natten_backend)
    torch.manual_seed(7000 + kernel_size * 110 + second_dilation)
    def layer(dilation):
        return NeighborhoodAttention2D(attention=_make_natten(
            natten_backend, 8, 2, kernel_size=kernel_size, dilation=dilation
        ))
    base = nn.Sequential(layer(1), layer(second_dilation))
    radius = (kernel_size - 1) * (1 + second_dilation) // 2
    query_shape = (5, 7)
    tile_hw = tuple(size + 2 * radius for size in query_shape)
    image_shape = [tile_hw[0] + 6, tile_hw[1] + 8]
    for axis, extent in enumerate(query_shape):
        while image_shape[axis] % extent == 0:
            image_shape[axis] += 1
    torch.manual_seed(8000)
    image = torch.randn(1, 8, *image_shape, device="cuda")
    upstream = torch.randn_like(image)
    native, stream, _ = _run_reference_comparison(
        base, image, upstream, query_shape, (1, 8, *tile_hw),
        _parity_registry() if second_dilation == 2 else None,
    )
    _assert_spatial_regions_match(stream["output"], native["output"], query_shape, radius, "streaming output")
    _assert_spatial_regions_match(stream["input"], native["input"], query_shape, radius, "streaming input gradient")
    for name in native:
        if name not in {"output", "input"}:
            torch.testing.assert_close(stream[name], native[name], rtol=2e-4, atol=2e-5, msg=name)
