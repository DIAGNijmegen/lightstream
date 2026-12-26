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
    return SimpleNamespace(forward=InterpolationGeometry().forward(context),
                           backward_valid_lost=Lost(1, 2, 3, 4),
                           upsample_backward_input_lost=Lost(2, 1, 0, 3))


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
    assert layer.upsample_forward_output_lost == result.forward.output.lost
    assert layer.backward_valid_lost == Lost(1, 2, 3, 4)
    assert layer.upsample_backward_input_lost == (Lost(2, 1, 0, 3) if mode == "bilinear" else None)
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


@pytest.mark.cpu_safe
def test_missing_reverse_geometry_and_preserved_module_state():
    reference = nn.Upsample(scale_factor=2, mode="nearest")
    reference.register_buffer("extra", torch.tensor(1), persistent=False)
    child = nn.Identity().eval()
    reference.add_module("child", child)
    handle = reference.register_forward_hook(lambda module, args, output: None)
    with pytest.raises(ValueError, match="explicit reverse losses"):
        StreamingUpsample2d.from_reference(reference, geometry("nearest").forward)
    layer = StreamingUpsample2d.from_reference(reference, geometry("nearest"))
    assert layer.extra is reference.extra and layer.child is child
    assert not layer.child.training
    assert layer._forward_hooks is reference._forward_hooks
    handle.remove()
    assert not layer._forward_hooks
    assert layer.to_reference() is reference and not child.training


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nearest_shifted_tile_masks_interior_not_true_edge():
    source = torch.ones(1, 1, 3, 4, device="cuda", dtype=torch.float64, requires_grad=True)
    layer = StreamingUpsample2d.from_reference(nn.Upsample(scale_factor=2, mode="nearest"), geometry("nearest"))
    layer.backward_valid_lost = Lost(0, 1, 0, 1)
    layer.begin_tile(SimpleNamespace(input_box=Box(0, 3, 5, 4, Sides(False, True, True, True))))
    layer(source).sum().backward()
    assert torch.all(source.grad[..., 0] == 0)
    assert torch.all(source.grad[..., 1:] == 4)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_missing_tile_context_has_actionable_error():
    layer = StreamingUpsample2d.from_reference(nn.Upsample(scale_factor=2, mode="nearest"), geometry("nearest"))
    with pytest.raises(RuntimeError, match="begin_tile.*boundary sides"):
        layer(torch.ones(1, 1, 3, 4, device="cuda"))


@pytest.mark.cpu_safe
def test_full_backward_hook_registered_after_installation_survives_restoration():
    reference = nn.Upsample(scale_factor=2, mode="nearest")
    assert reference._is_full_backward_hook is None
    layer = StreamingUpsample2d.from_reference(reference, geometry("nearest"))
    handle = layer.register_full_backward_hook(lambda module, grad_in, grad_out: None)
    restored = layer.to_reference()
    assert restored is reference and restored._is_full_backward_hook is True
    assert restored._backward_hooks is layer._backward_hooks
    handle.remove()
    assert not restored._backward_hooks


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_standalone_nearest_forward_without_tile_context():
    source = torch.ones(1, 1, 3, 4, device="cuda", dtype=torch.float64)
    for layer in (StreamingUpsample2d(scale_factor=2, mode="nearest"),
                  StreamingUpsample2d.from_torch_upsample(nn.Upsample(scale_factor=2, mode="nearest"))):
        torch.testing.assert_close(layer(source), F.interpolate(source, scale_factor=2, mode="nearest"))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_standalone_nearest_backward_requires_boundary_sides():
    source = torch.ones(1, 1, 3, 4, device="cuda", requires_grad=True)
    layer = StreamingUpsample2d(scale_factor=2, mode="nearest")
    with pytest.raises(RuntimeError, match="nearest backward.*begin_tile.*boundary sides"):
        layer(source).sum().backward()
