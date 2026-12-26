"""Data-only installation and lifecycle contracts for upsampling."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.rules import Spatial
from lightstream.core.geometry import Box, Lost, Sides
from lightstream.core.layers.upsample import StreamingUpsample2d



def geometry(mode):
    grid = Spatial(8, 8, 2, (4, 4), (0, 0), Lost(0, 0, 0, 0))
    context = OperatorContext("resize", "resize_1", (Operand("x"),), (),
                              (SpatialOperand("x", grid),),
                              (mode, 2, None if mode == "nearest" else False))
    return InterpolationGeometry().forward(context)


@pytest.mark.cpu_safe
@pytest.mark.parametrize("mode,corners", [("nearest", None), ("bilinear", False)])
def test_installation_preserves_reference_and_stride_metadata(mode, corners):
    reference = nn.Upsample(scale_factor=2, mode=mode, align_corners=corners)
    reference.eval()
    result = geometry(mode)
    layer = StreamingUpsample2d.from_reference(reference, result)
    assert layer.reference_type is nn.Upsample
    assert layer.scale_factor_hw == (2, 2)
    assert layer.pre_upsample_output_stride.tolist() == [1, 4, 4]
    assert layer.post_upsample_output_stride.tolist() == [1, 2, 2]
    assert layer.upsample_forward_output_lost == result.output.lost
    assert layer.backward_valid_lost == Lost(0, 0, 0, 0)
    assert not layer.training
    assert layer.to_reference() is reference
    assert reference.mode == mode and reference.align_corners == corners
    assert reference.scale_factor == 2 and not reference.training


@pytest.mark.cpu_safe
def test_tile_state_is_snapshotted_and_pass_reset_keeps_geometry():
    layer = StreamingUpsample2d.from_reference(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), geometry("bilinear"))
    sides = Sides(False, True, True, False)
    box = Box(9, 8, 7, 8, sides)
    layer.begin_tile(SimpleNamespace(input_box=box))
    previous = layer.input_loc
    box.y = 100
    layer.begin_tile(SimpleNamespace(input_box=Box(13, 8, 11, 8, sides)))
    assert previous.y == 9 and previous.sides == sides
    layer.begin_pass(None, "backward")
    assert layer.input_loc == Box(0, 0, 0, 0, None)
    assert layer.seen_indices == Box(0, 0, 0, 0, None)
    assert layer.pre_upsample_output_stride.tolist() == [1, 4, 4]
    assert layer.output_stride.tolist() == [1, 2, 2]


@pytest.mark.cpu_safe
def test_mismatched_mode_fails_before_installation():
    reference = nn.Upsample(scale_factor=2, mode="nearest")
    with pytest.raises(ValueError, match="mode must match"):
        StreamingUpsample2d.from_reference(reference, geometry("bilinear"))


@pytest.mark.cpu_safe
def test_mismatched_scale_fails_before_installation():
    reference = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
    with pytest.raises(ValueError, match="scale must match"):
        StreamingUpsample2d.from_reference(reference, geometry("bilinear"))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,tile", [(9, 6), (17, 8), (21, 10)])
def test_cuda_fp64_shifted_bilinear_shared_input_gradients(width, tile):
    """Disjoint output ownership must sum overlapping low-resolution gradients."""
    torch.manual_seed(614)
    source = torch.randn(1, 1, 5, width, dtype=torch.float64, device="cuda")
    upstream = torch.randn(1, 1, 10, 2 * width, dtype=torch.float64, device="cuda")
    reference = source.detach().clone().requires_grad_(True)
    F.interpolate(reference, scale_factor=2, mode="bilinear", align_corners=False).backward(upstream)
    streamed = source.detach().clone().requires_grad_(True)
    layer = StreamingUpsample2d.from_reference(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), geometry("bilinear")
    )
    layer.upsample_backward_input_lost = Lost(1, 1, 1, 1)
    starts = list(range(0, width - tile, tile - 2)) + [width - tile]
    boundaries = [0] + [starts[index + 1] + 1 for index in range(len(starts) - 1)] + [width]
    for index, start in enumerate(starts):
        layer.begin_tile(SimpleNamespace(input_box=Box(0, 5, start, tile,
            Sides(start == 0, True, start + tile == width, True))))
        output = layer(streamed[..., start:start + tile])
        left, right = 2 * (boundaries[index] - start), 2 * (boundaries[index + 1] - start)
        output[..., left:right].backward(upstream[..., 2 * boundaries[index]:2 * boundaries[index + 1]])
    torch.testing.assert_close(streamed.grad, reference.grad, atol=1e-11, rtol=1e-9)
