"""Convolution installation controls, with CUDA-only numerical execution."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream.core.geometry import Box, Sides
from lightstream.core.layers.conv import StreamingConv2d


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
    layer.begin_pass(None, "backward")
    assert layer.seen_indices == Box(0, 0, 0, 0, None)
    assert layer.input_loc == Box(0, 0, 0, 0, None)
    assert layer.output_stride.tolist() == [1, 2, 4]


@pytest.mark.cpu_safe
def test_rejects_mismatched_convolution_metadata():
    reference = nn.Conv2d(2, 2, 3, padding=1)
    other = nn.Conv2d(2, 2, 3, padding=2, dilation=2)
    with pytest.raises(ValueError, match="geometry must match"):
        StreamingConv2d.from_reference(reference, geometry(other))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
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
