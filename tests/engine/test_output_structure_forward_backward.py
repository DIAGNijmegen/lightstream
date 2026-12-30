from copy import deepcopy

from tests.engine.helpers import _metadata_only_scnn

from types import MappingProxyType
import torch.nn as nn
import pytest
import torch

from lightstream.core.geometry import Box, Sides
from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.layers import StreamingConv2d

@pytest.mark.cpu_safe
def test_flatten_output_paths_preserve_nested_order_and_names():
    output = {
        "p_fused": torch.zeros(1),
        "loss_components": ((torch.ones(1), torch.ones(2)),),
    }

    flat, _, paths = _flatten_output_structure(output, include_paths=True)

    assert paths == ["loss_components[0][0]", "loss_components[0][1]", "p_fused"]
    assert [tensor.numel() for tensor in flat] == [1, 2, 1]

@pytest.mark.cpu_safe
def test_named_output_strides_provides_immutable_path_lookup():
    scnn = _metadata_only_scnn(nn.Identity())
    scnn.geometry.output_metadata = (
        MappingProxyType({"path": "loss_components[0][0]", "stride": (8, 8)}),
        MappingProxyType({"path": "p_fused", "stride": (1, 1)}),
    )

    assert scnn.named_output_strides["loss_components[0][0]"] == (8, 8)
    assert scnn.named_output_strides["p_fused"] == (1, 1)
    with pytest.raises(TypeError):
        scnn.named_output_strides["p_fused"] = (4, 4)


@pytest.mark.cuda
def test_strided_conv_backward_accepts_gap_before_shifted_final_replay_row():
    """A diagnostic cursor gap must not discard any dependency gradients."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for the native and replay convolution")
    torch.manual_seed(93)
    streaming = StreamingConv2d(1, 2, kernel_size=3, stride=2, padding=1).double().cuda()
    reference = deepcopy(streaming.to_reference())
    streaming.output_stride = torch.tensor([1, 1, 1])

    replay_tiles = (
        (torch.randn(1, 1, 9, 7, dtype=torch.double, device="cuda"), 0),
        (torch.randn(1, 1, 3, 7, dtype=torch.double, device="cuda"), 12),
    )
    expected_input_gradients = []
    actual_input_gradients = []

    for index, (tile, input_y) in enumerate(replay_tiles):
        reference_input = tile.detach().clone().requires_grad_(True)
        streaming_input = tile.detach().clone().requires_grad_(True)
        streaming.input_loc = Box(
            input_y,
            tile.shape[2],
            0,
            tile.shape[3],
            Sides(True, index == 0, True, index == len(replay_tiles) - 1),
        )

        reference_output = reference(reference_input)
        streaming_output = streaming(streaming_input)
        output_gradient = torch.randn_like(reference_output)
        reference_output.backward(output_gradient)
        streaming_output.backward(output_gradient)

        expected_input_gradients.append(reference_input.grad)
        actual_input_gradients.append(streaming_input.grad)
        if index == 0:
            assert streaming.seen_indices.height == 5
        else:
            projected_data_y = input_y // streaming.stride[0]
            assert projected_data_y == 6

    assert streaming.seen_indices.y == 6
    assert streaming.seen_indices.height == 8
    for actual, expected in zip(actual_input_gradients, expected_input_gradients):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(streaming.weight.grad, reference.weight.grad)
    torch.testing.assert_close(streaming.bias.grad, reference.bias.grad)
