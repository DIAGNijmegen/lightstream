"""Convolution installation controls, with CUDA-only numerical execution."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream.core.geometry import Box, Sides, _new_value_indices
from lightstream.core.layers.conv import StreamingConv2d, _update_seen_indices


def geometry(module, input_stride=(2, 4)):
    return SimpleNamespace(size_metadata=(module.kernel_size, module.stride,
                                           module.padding, module.dilation, input_stride))


@pytest.mark.cpu_safe
def test_tied_parameters_and_optimizer_bindings_survive_round_trip():
    first = nn.Conv2d(2, 2, 3, padding=2, dilation=2).double().eval()
    second = nn.Conv2d(2, 2, 3, padding=2, dilation=2).double().eval()
    second.weight = first.weight
    optimizer = torch.optim.SGD([first.weight, first.bias, second.bias], lr=0.1)
    installed_first = StreamingConv2d.from_reference(first, geometry(first))
    installed_second = StreamingConv2d.from_reference(second, geometry(second))
    assert installed_first.weight is installed_second.weight is first.weight
    assert optimizer.param_groups[0]["params"][0] is installed_first.weight
    assert installed_first.bias is first.bias
    assert installed_first.weight.dtype == torch.float64
    assert installed_first.dilation == (2, 2) and not installed_first.training
    assert installed_first.output_stride.tolist() == [1, 2, 4]
    assert installed_first.to_reference() is first
    assert installed_second.to_reference() is second
    assert first.weight is second.weight


@pytest.mark.cpu_safe
def test_tile_location_snapshot_and_pass_reset():
    reference = nn.Conv2d(2, 2, 3, padding=1)
    layer = StreamingConv2d.from_reference(reference, geometry(reference))
    box = Box(1, 8, 2, 8, Sides(True, True, False, False))
    layer.begin_tile(SimpleNamespace(input_box=box))
    first = layer.input_loc
    box.y = 90
    layer.begin_tile(SimpleNamespace(input_box=Box(5, 8, 6, 8, box.sides)))
    assert first.y == 1 and first.x == 2
    layer.seen_indices = Box(4, 3, 2, 1, None)
    layer.tile_output_box = Box(8, 7, 6, 5, None)
    layer.begin_pass(None, "backward")
    assert layer.seen_indices == Box(0, 0, 0, 0, None)
    assert layer.tile_output_box == Box(0, 0, 0, 0, None)
    assert layer.input_loc == Box(0, 0, 0, 0, None)
    assert layer.output_stride.tolist() == [1, 2, 4]


@pytest.mark.cpu_safe
def test_convolution_cursor_tracks_projected_gaps_and_shifted_overlap():
    """Stride-two sampling can skip a column of the preceding convolution."""
    shape = (1, 3, 7, 7)
    cursor = Box(0, 0, 0, 0, None)
    # The last row overlaps the previous projection, which ends at 15.
    for y, row_boundary, row_end in ((0, 0, 7), (8, 8, 15), (10, 15, 17)):
        for x in (0, 8, 10):
            location = Box(y, 0, x, 0, None)
            if x == 8 or (y == 8 and x == 0):
                # The same gap is illegal on a head's actual ownership grid.
                with pytest.raises(AssertionError):
                    _new_value_indices(shape, location, cursor)
            _update_seen_indices(shape, location, cursor)
            assert cursor == Box(row_boundary, row_end, x + shape[-1], 0, None)


@pytest.mark.cpu_safe
def test_rejects_mismatched_convolution_metadata():
    reference = nn.Conv2d(2, 2, 3, padding=1)
    other = nn.Conv2d(2, 2, 3, padding=2, dilation=2)
    with pytest.raises(ValueError, match="geometry must match"):
        StreamingConv2d.from_reference(reference, geometry(other))


@pytest.mark.cuda
@pytest.mark.parametrize("height,width", [(12, 12), (13, 15), (25, 27)])
def test_cuda_fp64_shared_weight_optimizer_control(height, width):
    torch.manual_seed(119)
    first = nn.Conv2d(2, 2, 3, padding=2, dilation=2).cuda().double().eval()
    second = nn.Conv2d(2, 2, 3, padding=2, dilation=2).cuda().double().eval()
    second.weight = first.weight
    reference_first, reference_second = deepcopy((first, second))
    optimizer = torch.optim.SGD([first.weight, first.bias, second.bias], lr=0.01)
    reference_optimizer = torch.optim.SGD([reference_first.weight, reference_first.bias,
                                           reference_second.bias], lr=0.01)
    a = StreamingConv2d.from_reference(first, geometry(first, (1, 1)))
    b = StreamingConv2d.from_reference(second, geometry(second, (1, 1)))
    # Keep one host cursor and exercise a device-resident stride on its alias.
    # Both branches share a CUDA weight and receive the same CUDA upstream.
    assert a.output_stride.device.type == b.output_stride.device.type == "cpu"
    b.output_stride = b.output_stride.to(device=second.weight.device)
    assert b.output_stride.is_cuda and a.weight.is_cuda and b.weight.is_cuda
    sides = Sides(True, True, True, True)
    for layer in (a, b):
        layer.begin_tile(SimpleNamespace(input_box=Box(0, height, 0, width, sides)))
    image = torch.randn(1, 2, height, width, device="cuda", dtype=torch.float64)
    x = image.detach().clone().requires_grad_(True)
    expected_x = image.detach().clone().requires_grad_(True)
    upstream = torch.randn_like(image)
    actual = a(x) + b(x)
    expected = reference_first(expected_x) + reference_second(expected_x)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-9)
    actual.backward(upstream)
    # The cursor stores the bottom edge in height and the next column in x.
    for layer in (a, b):
        assert (layer.seen_indices.height, layer.seen_indices.x) == (height, width)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, expected_x.grad, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(a.weight.grad, reference_first.weight.grad, atol=1e-11, rtol=1e-9)
    for actual_bias, expected_bias in ((a.bias, reference_first.bias), (b.bias, reference_second.bias)):
        torch.testing.assert_close(actual_bias.grad, expected_bias.grad, atol=1e-11, rtol=1e-9)
    optimizer.step()
    reference_optimizer.step()
    assert a.weight is b.weight is first.weight
    torch.testing.assert_close(a.weight, reference_first.weight, atol=1e-11, rtol=1e-9)
    assert a.to_reference() is first and b.to_reference() is second


@pytest.mark.cpu_safe
def test_strided_frozen_reduced_precision_state_and_hooks_round_trip():
    reference = nn.Conv2d(2, 3, 3, stride=(2, 3), padding=1).to(dtype=torch.float16)
    reference.weight.requires_grad_(False)
    reference.bias.grad = torch.ones_like(reference.bias)
    gradient = reference.bias.grad
    reference.register_buffer("temporary", torch.tensor(5), persistent=False)
    reference.add_module("child", nn.Identity().eval())
    handle = reference.register_full_backward_hook(lambda module, inputs, outputs: None)
    layer = StreamingConv2d.from_reference(reference, geometry(reference, (4, 6)))
    assert layer.stride == (2, 3) and layer.output_stride.tolist() == [1, 4, 6]
    assert layer.weight is reference.weight and not layer.weight.requires_grad
    assert layer.weight.dtype == torch.float16 and layer.bias.grad is gradient
    assert layer.temporary is reference.temporary and "temporary" not in layer.state_dict()
    assert layer.child is reference.child and not layer.child.training
    assert layer._backward_hooks is reference._backward_hooks
    assert layer._is_full_backward_hook is True
    restored = layer.to_reference()
    assert restored is reference and restored.bias.grad is gradient
    assert not restored.child.training and restored._is_full_backward_hook is True
    handle.remove()
    assert not layer._backward_hooks


@pytest.mark.cpu_safe
def test_standalone_restoration_retains_parameters_gradients_and_hooks():
    layer = StreamingConv2d(2, 3, 1, bias=False).double().eval()
    layer.weight.requires_grad_(False)
    layer.weight.grad = torch.ones_like(layer.weight)
    weight, gradient = layer.weight, layer.weight.grad
    optimizer = torch.optim.SGD([weight], lr=0.1)
    handle = layer.register_full_backward_hook(lambda module, inputs, outputs: None)
    restored = layer.to_reference()
    assert restored.weight is weight and restored.bias is None
    assert restored.weight.grad is gradient and not restored.weight.requires_grad
    assert optimizer.param_groups[0]["params"][0] is restored.weight
    assert restored.weight.dtype == torch.float64 and not restored.training
    assert restored._backward_hooks is layer._backward_hooks
    assert restored._is_full_backward_hook is True
    handle.remove()
    assert not restored._backward_hooks
