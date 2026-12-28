"""Isolate the controlled NATTEN softmax, weighted-value and projection paths."""

import pytest
import torch
from torch.nn import functional as F

from lightstream.core.layers import NeighborhoodAttention2D
from tests.layers.test_natten_differential_diagnostics import _report
from tests.layers.test_streamingneighborhoodattention import (
    _make_natten,
    _natten_diagnostic_ieee_fp32,
    natten_backend,
)


def _explicit_weighted_value(probabilities, values, kernel_size):
    """Sum the same supplied weights and values on shifted 2D windows."""
    batch, heads, height, width, channels = values.shape
    y = torch.arange(height, device=values.device)
    x = torch.arange(width, device=values.device)
    offsets = torch.arange(kernel_size, device=values.device)
    ky = (y - kernel_size // 2).clamp(0, height - kernel_size)[:, None] + offsets
    kx = (x - kernel_size // 2).clamp(0, width - kernel_size)[:, None] + offsets
    windows = values[:, :, ky[:, None, :, None], kx[None, :, None, :], :]
    weights = probabilities.reshape(batch, heads, height, width, kernel_size, kernel_size)
    return (weights.unsqueeze(-1) * windows).sum(dim=(-3, -2)).reshape(
        batch, heads, height, width, channels
    )


@pytest.mark.cuda
@pytest.mark.natten
def test_controlled_attention_weighted_value_precision(natten_backend):
    """Compare identical operands across softmax, NA-AV and output projection.

    The full image and its top-left tile share a 3x3 query region whose
    neighborhoods are identical. NATTEN's TF32 flag is restored afterward.
    """
    from natten.functional import na2d_av, na2d_qk

    uniform = torch.full((1, 1, 3, 4, 9), 1 / 9, device="cuda", dtype=torch.float64)
    simple_values = torch.arange(12, device="cuda", dtype=torch.float64).reshape(1, 1, 3, 4, 1)
    expected_mean = torch.tensor([5, 5, 6, 6], device="cuda", dtype=torch.float64)
    expected_mean = expected_mean.reshape(1, 1, 1, 4, 1).expand_as(simple_values)
    torch.testing.assert_close(
        _explicit_weighted_value(uniform, simple_values, 3), expected_mean,
        rtol=2e-4, atol=2e-5,
    )

    attention = _make_natten(natten_backend, channels=4, heads=1, kernel_size=3, dilation=1)
    bias = torch.arange(25, device="cuda", dtype=torch.float32).reshape(1, 5, 5) / 20
    with torch.no_grad():
        attention.qkv.weight.zero_()
        attention.qkv.bias.zero_()
        attention.qkv.weight[8:12].copy_(torch.eye(4, device="cuda"))
        attention.proj.weight.copy_(torch.eye(4, device="cuda"))
        attention.proj.bias.zero_()
        attention.rpb.copy_(bias)
    module = NeighborhoodAttention2D(attention=attention)
    full_image = torch.arange(100, device="cuda", dtype=torch.float32).reshape(1, 4, 5, 5) / 100
    images = {"full": full_image, "tile": full_image[..., :4, :4].contiguous()}
    old_tf32 = natten_backend.is_tf32_in_gemm_na_enabled()
    has_tf32 = natten_backend.has_tf32_gemm()
    convolution = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(convolution, "fp32_precision"):
        torch_precision = f"matmul={torch.backends.cuda.matmul.fp32_precision}, conv={convolution.fp32_precision}"
    else:
        torch_precision = (f"matmul={torch.get_float32_matmul_precision()}, "
                           f"cudnn_allow_tf32={torch.backends.cudnn.allow_tf32}")
    print(f"NATTEN_ISOLATE backend: gemm={natten_backend.is_gemm_na_enabled()}, "
          f"initial_tf32={old_tf32}, has_tf32_gemm={has_tf32}, "
          f"fused_na={natten_backend.is_fused_na_enabled()}, fna={natten_backend.is_fna_enabled()}, "
          f"torch_precision=({torch_precision})")
    try:
        for enabled in (False, True):
            if enabled and not has_tf32:
                print("NATTEN_ISOLATE tf32_on: unavailable on this backend")
                continue
            natten_backend.use_tf32_in_gemm_na(enabled)
            policy = "tf32_on" if enabled else "tf32_off"
            records = {}
            for shape_name, image in images.items():
                _, _, height, width = image.shape
                query = torch.zeros(1, 1, height, width, 4, device="cuda")
                values = image.permute(0, 2, 3, 1).unsqueeze(1).contiguous()
                logits = na2d_qk(query, query, kernel_size=3, rpb=bias)
                softmax32 = logits.softmax(dim=-1)
                softmax64 = logits.double().softmax(dim=-1)
                _report(f"{policy}.{shape_name}.softmax_fp32_vs_fp64", softmax32, softmax64)

                native = na2d_av(softmax32, values, kernel_size=3)
                explicit32 = _explicit_weighted_value(softmax32, values, 3)
                explicit64 = _explicit_weighted_value(softmax32.double(), values.double(), 3)
                _report(f"{policy}.{shape_name}.av_native_vs_fp64", native, explicit64)
                _report(f"{policy}.{shape_name}.av_native_vs_fp32", native, explicit32)
                _report(f"{policy}.{shape_name}.av_fp32_vs_fp64", explicit32, explicit64)

                native_nhwc = native.permute(0, 2, 3, 1, 4).reshape(1, height, width, 4)
                projected32 = F.linear(native_nhwc, attention.proj.weight, attention.proj.bias)
                projected64 = F.linear(
                    native_nhwc.double(), attention.proj.weight.double(), attention.proj.bias.double()
                )
                _report(f"{policy}.{shape_name}.projection_fp32_vs_fp64", projected32, projected64)
                _report(
                    f"{policy}.{shape_name}.module_vs_reconstructed",
                    module(image), projected32.permute(0, 3, 1, 2),
                )
                records[shape_name] = {
                    "logits": logits, "softmax": softmax32, "native": native,
                    "explicit32": explicit32, "explicit64": explicit64,
                }

            # Query coordinates 0..2 have identical neighborhoods in both
            # shapes; compare them without mixing in artificial tile borders.
            for name in ("logits", "softmax", "native", "explicit32", "explicit64"):
                _report(
                    f"{policy}.shared_queries.{name}_full_vs_tile",
                    records["full"][name][:, :, :3, :3],
                    records["tile"][name][:, :, :3, :3],
                )
    finally:
        natten_backend.use_tf32_in_gemm_na(old_tf32)
