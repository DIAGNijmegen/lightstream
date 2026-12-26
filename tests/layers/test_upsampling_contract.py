"""Data-only installation and lifecycle contracts for upsampling."""

from types import SimpleNamespace

import pytest
from torch import nn

from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.rules import Spatial
from lightstream.core.geometry import Box, Lost, Sides
from lightstream.core.layers.upsample import StreamingUpsample2d


pytestmark = pytest.mark.cpu_safe


def geometry(mode):
    grid = Spatial(8, 8, 2, (4, 4), (0, 0), Lost(0, 0, 0, 0))
    context = OperatorContext("resize", "resize_1", (Operand("x"),), (),
                              (SpatialOperand("x", grid),),
                              (mode, 2, None if mode == "nearest" else False))
    return InterpolationGeometry().forward(context)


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


def test_mismatched_mode_fails_before_installation():
    reference = nn.Upsample(scale_factor=2, mode="nearest")
    with pytest.raises(ValueError, match="mode must match"):
        StreamingUpsample2d.from_reference(reference, geometry("bilinear"))
