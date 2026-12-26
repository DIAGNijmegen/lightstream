from tests.engine.helpers import _metadata_only_scnn

from lightstream.core.layers import (
    ChannelLayerNorm,
    LayerScale,
    StatisticsProbe,
    StreamingChannelLayerNorm,
    StreamingConv2d,
    StreamingLayerScale,
    StreamingMerge,
    StreamingUpsample2d,
)
from lightstream.core.scnn.utils import Lost
from lightstream.core.engine.model_tile_geometry import ModelTileGeometry
from lightstream.core.scnn.scnn import StreamingCNN
from lightstream.core.engine.tiled_forward_state import TiledForwardState
from lightstream.core.engine.layer_conversion import convert_modules_for_streaming, reset_converted_modules
import logging
import math
import torch.nn as nn
import pytest
import torch

class _BackwardReplayPrecisionProbe(StreamingConv2d):
    """Record the precision selected for the activation entering replay."""

    def __init__(self, channels):
        super().__init__(channels, channels, kernel_size=1)
        self.record_replay = False
        self.replay_states = []

    def forward(self, input):
        if self.record_replay:
            self.replay_states.append(
                (torch.is_autocast_enabled("cuda"), input.dtype)
            )
        return super().forward(input)

def _conv2d_backward_valid_lost_for_dilation(dilation):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = TiledForwardState()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cpu")
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = nn.Conv2d(1, 1, kernel_size=2, stride=2, dilation=dilation, bias=False)
    module.weight.data.fill_(1)
    inpt = torch.ones(1, 1, 8, 8, requires_grad=True)
    output = module(inpt)
    scnn.geometry.module_stats[module] = {}

    output.sum().backward()
    scnn._backward_gather_statistics_hook(module, (inpt.grad,), (torch.ones_like(output),))

    return scnn.geometry.module_stats[module]["backward_valid_lost"]

def _seen_indices_by_module(scnn: StreamingCNN):
    return {
        name: (
            module.seen_indices.y,
            module.seen_indices.height,
            module.seen_indices.x,
            module.seen_indices.width,
            module.seen_indices.sides,
        )
        for name, module in scnn.stream_module.named_modules()
        if hasattr(module, "seen_indices")
    }


class _BackwardReplayPrecisionProbe(StreamingConv2d):
    """Record the precision selected for the activation entering replay."""

    def __init__(self, channels):
        super().__init__(channels, channels, kernel_size=1)
        self.record_replay = False
        self.replay_states = []

    def forward(self, input):
        if self.record_replay:
            self.replay_states.append(
                (torch.is_autocast_enabled("cuda"), input.dtype)
            )
        return super().forward(input)
def _conv2d_backward_valid_lost_for_dilation(dilation):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = TiledForwardState()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cpu")
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = nn.Conv2d(1, 1, kernel_size=2, stride=2, dilation=dilation, bias=False)
    module.weight.data.fill_(1)
    inpt = torch.ones(1, 1, 8, 8, requires_grad=True)
    output = module(inpt)
    scnn.geometry.module_stats[module] = {}

    output.sum().backward()
    scnn._backward_gather_statistics_hook(module, (inpt.grad,), (torch.ones_like(output),))

    return scnn.geometry.module_stats[module]["backward_valid_lost"]
def _seen_indices_by_module(scnn: StreamingCNN):
    return {
        name: (
            module.seen_indices.y,
            module.seen_indices.height,
            module.seen_indices.x,
            module.seen_indices.width,
            module.seen_indices.sides,
        )
        for name, module in scnn.stream_module.named_modules()
        if hasattr(module, "seen_indices")
    }

def test_internal_alignment_combines_input_stride_with_local_pool_stride():
    encoder = nn.Conv2d(3, 3, kernel_size=1, stride=8)
    pool = nn.AvgPool2d(kernel_size=64, stride=64)
    scnn = _metadata_only_scnn(nn.Sequential(encoder, pool))
    scnn.geometry.module_stats[encoder] = {
        "output_stride": torch.tensor([1, 1, 1]),
        "stride": torch.tensor([1, 8, 8]),
    }
    scnn.geometry.module_stats[pool] = {
        "output_stride": torch.tensor([1, 8, 8]),
        "stride": torch.tensor([1, 64, 64]),
    }

    assert scnn._compute_internal_alignment() == (512, 512)

def test_internal_alignment_uses_lcm_not_numerical_maximum():
    conv4 = nn.Conv2d(3, 3, kernel_size=1, stride=4)
    conv6 = nn.Conv2d(3, 3, kernel_size=1, stride=6)
    scnn = _metadata_only_scnn(nn.ModuleList([conv4, conv6]))
    scnn.geometry.module_stats[conv4] = {
        "output_stride": torch.tensor([1, 1, 1]),
        "stride": torch.tensor([1, 4, 4]),
    }
    scnn.geometry.module_stats[conv6] = {
        "output_stride": torch.tensor([1, 1, 1]),
        "stride": torch.tensor([1, 6, 6]),
    }

    assert scnn._compute_internal_alignment() == (12, 12)

@pytest.mark.cuda
@pytest.mark.cuda_integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("streaming_dtype", "expected_autocast", "expected_activation_dtype"),
    [
        (torch.float32, False, torch.float32),
        (torch.bfloat16, True, torch.bfloat16),
    ],
)
def test_backward_replay_uses_autocast_only_for_low_precision(
    streaming_dtype, expected_autocast, expected_activation_dtype
):
    if streaming_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA bfloat16 is required")

    module = nn.Sequential(
        StreamingConv2d(3, 4, kernel_size=1),
        _BackwardReplayPrecisionProbe(4),
    ).to(device="cuda", dtype=streaming_dtype)
    streaming = StreamingCNN(
        module,
        tile_shape=(1, 3, 4, 4),
        dtype=streaming_dtype,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
    )
    assert all(parameter.dtype == streaming_dtype for parameter in module.parameters())

    image = torch.randn(1, 3, 4, 4, device="cuda", dtype=streaming_dtype)
    output = streaming(image)
    probe = next(
        child
        for child in streaming.stream_module.modules()
        if isinstance(child, _BackwardReplayPrecisionProbe)
    )
    probe.replay_states.clear()
    probe.record_replay = True

    streaming.backward(image, torch.ones_like(output))

    assert probe.replay_states
    assert all(
        state == (expected_autocast, expected_activation_dtype)
        for state in probe.replay_states
    )

def test_convert_and_reset_every_supported_layer_type():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = TiledForwardState()
    scnn._streaming_reducers = []

    conv = nn.Conv2d(3, 3, kernel_size=1)
    norm = ChannelLayerNorm(3)
    scale = LayerScale((1, 3, 1, 1))
    upsample = nn.Upsample(scale_factor=2, mode="nearest")
    probe = StatisticsProbe()
    merge = StreamingMerge("add")
    model = nn.ModuleList([conv, norm, scale, upsample, probe, merge])

    stats = {
        "grad_lost": Lost(0, 0, 0, 0),
        "output_stride": torch.tensor([1, 1, 1]),
    }
    scnn.geometry.module_stats = {
        conv: dict(stats),
        norm: dict(stats),
        scale: dict(stats),
        upsample: dict(stats),
    }

    converted = convert_modules_for_streaming(model, scnn.geometry, scnn._streaming_reducers)

    assert isinstance(converted[0], StreamingConv2d)
    assert isinstance(converted[1], StreamingChannelLayerNorm)
    assert isinstance(converted[2], StreamingLayerScale)
    assert isinstance(converted[3], StreamingUpsample2d)
    assert converted[4] is probe
    assert converted[5] is merge

    restored = reset_converted_modules(converted, scnn.geometry)

    assert type(restored[0]) is nn.Conv2d
    assert type(restored[1]) is ChannelLayerNorm
    assert type(restored[2]) is LayerScale
    assert type(restored[3]) is nn.Upsample
    assert restored[4] is probe
    assert restored[5] is merge

def test_forward_statistics_store_and_preserve_dilated_conv2d_dilation():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = TiledForwardState()
    nn.Module.__init__(scnn)
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cpu")
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = nn.Conv2d(3, 4, kernel_size=3, padding=(2, 3), dilation=(2, 3), bias=False)
    scnn.stream_module = nn.Sequential(module)
    inpt = torch.ones(1, 3, 16, 16)

    with torch.no_grad():
        output = module(inpt)
        scnn._forward_gather_statistics_hook(module, (inpt,), output)

    module_stats = scnn.geometry.module_stats[module]
    assert module_stats["dilation"] == (1, 2, 3)

    scnn.geometry.output_stride = torch.tensor([1, 1, 1])
    scnn.geometry.tile_output_lost = Lost(0, 0, 0, 0)
    scnn.geometry.tile_output_lost_all = [scnn.geometry.tile_output_lost]
    scnn.geometry.tile_gradient_lost = Lost(0, 0, 0, 0)
    scnn.geometry.tile_output_shape = torch.Size([1, 4, 16, 16])
    scnn.geometry.tile_output_shapes = [scnn.geometry.tile_output_shape]
    scnn.geometry.output_stride_per_output = [scnn.geometry.output_stride]
    scnn.geometry.output_spec = ("tensor", None)

    scnn.geometry.required_input_alignment = (1, 1)
    scnn.geometry.output_metadata = ()
    state = scnn.get_tile_cache()
    restored = StreamingCNN.__new__(StreamingCNN)
    restored.geometry = ModelTileGeometry()
    restored._forward_state = TiledForwardState()
    nn.Module.__init__(restored)
    restored.stream_module = scnn.stream_module
    restored.geometry.module_stats = {}
    restored.disable = lambda: None
    restored.enable = lambda: None

    restored.load_tile_cache(state)

    assert restored.geometry.module_stats[module]["dilation"] == (1, 2, 3)

def test_backward_statistics_use_dilated_effective_kernel_for_overlap():
    dilation_1_lost = _conv2d_backward_valid_lost_for_dilation(1)
    dilation_2_lost = _conv2d_backward_valid_lost_for_dilation(2)

    assert dilation_1_lost == Lost(0, 0, 0, 0)
    assert dilation_2_lost.top > dilation_1_lost.top
    assert dilation_2_lost.left > dilation_1_lost.left
    assert dilation_2_lost.bottom > dilation_1_lost.bottom
    assert dilation_2_lost.right > dilation_1_lost.right

def test_batch_norm_checkpoint_state_is_restored_and_does_not_affect_tile_cache():
    def configure(running_mean, running_var):
        model = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Conv2d(4, 2, kernel_size=3, padding=1),
        ).eval()
        with torch.no_grad():
            model[1].weight.copy_(torch.tensor([0.5, 1.5, 2.5, 3.5]))
            model[1].bias.copy_(torch.tensor([-1.0, -0.5, 0.5, 1.0]))
            model[1].running_mean.copy_(torch.tensor(running_mean))
            model[1].running_var.copy_(torch.tensor(running_var))
            model[1].num_batches_tracked.fill_(17)
        checkpoint_state = {name: value.clone() for name, value in model.state_dict().items()}

        scnn = StreamingCNN(
            model,
            tile_shape=(1, 3, 8, 8),
            deterministic=True,
            copy_to_gpu=False,
            statistics_on_cpu=False,
            normalize_on_gpu=False,
        )

        restored_state = scnn.stream_module.state_dict()
        assert restored_state.keys() == checkpoint_state.keys()
        for name, expected in checkpoint_state.items():
            torch.testing.assert_close(restored_state[name], expected, rtol=0, atol=0)
        return scnn.get_tile_cache()

    first_cache = configure(
        running_mean=[-100.0, -2.0, 5.0, 80.0],
        running_var=[0.01, 0.5, 10.0, 250.0],
    )
    second_cache = configure(
        running_mean=[90.0, 7.0, -4.0, -120.0],
        running_var=[300.0, 20.0, 0.25, 0.02],
    )

    def assert_identical_finite(first, second):
        assert type(first) is type(second)
        if isinstance(first, torch.Tensor):
            assert torch.isfinite(first).all()
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        elif isinstance(first, dict):
            assert first.keys() == second.keys()
            for key in first:
                assert_identical_finite(first[key], second[key])
        elif isinstance(first, (tuple, list)):
            assert len(first) == len(second)
            for first_value, second_value in zip(first, second):
                assert_identical_finite(first_value, second_value)
        elif isinstance(first, nn.Module):
            assert repr(first) == repr(second)
        elif isinstance(first, float):
            assert math.isfinite(first)
            assert first == second
        else:
            assert first == second

    assert_identical_finite(first_cache, second_cache)

def test_scnn_repeated_forward_backward_cycles_and_cached_statistics_reset_state():
    torch.manual_seed(5)

    def make_model():
        return nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=1, bias=True),
            nn.Softplus(),
            nn.Conv2d(5, 2, kernel_size=1, bias=True),
        ).eval()

    source = make_model()
    source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}

    scnn = StreamingCNN(
        source,
        tile_shape=(1, 3, 4, 4),
        deterministic=True,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
    )
    scnn.gather_input_gradient = True
    scnn._remove_hooks()
    scnn._register_input_saliency_hook()

    cached_source = make_model()
    cached_source.load_state_dict(source_state)
    cached_scnn = StreamingCNN(
        cached_source,
        tile_shape=(1, 3, 4, 4),
        deterministic=True,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
        state_dict=scnn.get_tile_cache(),
    )
    cached_scnn.gather_input_gradient = True
    cached_scnn._remove_hooks()
    cached_scnn._register_input_saliency_hook()

    def run_cycle(streaming_model: StreamingCNN, cycle: int):
        streaming_model.zero_grad(set_to_none=True)
        stream_input = (torch.rand(1, 3, 9, 11) + 0.05).requires_grad_(True)

        reference = make_model()
        reference.load_state_dict(source_state)
        reference.zero_grad(set_to_none=True)
        reference_input = stream_input.detach().clone().requires_grad_(True)
        reference_output = reference(reference_input)
        output_gradient = torch.full_like(reference_output, 0.19 + cycle * 0.11)
        torch.autograd.backward(reference_output, output_gradient)

        streaming_output = streaming_model.forward(stream_input)
        streaming_model.backward(stream_input, output_gradient.detach().clone())

        torch.testing.assert_close(streaming_output, reference_output.detach(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(streaming_model.saliency_map, reference_input.grad, rtol=1e-4, atol=1e-5)

        streaming_parameters = dict(streaming_model.stream_module.named_parameters())
        reference_parameters = dict(reference.named_parameters())
        assert streaming_parameters.keys() == reference_parameters.keys()
        for name, reference_parameter in reference_parameters.items():
            assert reference_parameter.grad is not None, name
            assert streaming_parameters[name].grad is not None, name
            torch.testing.assert_close(
                streaming_parameters[name].grad,
                reference_parameter.grad,
                rtol=1e-4,
                atol=1e-5,
                msg=lambda message, name=name: f"{name}: {message}",
            )

        return _seen_indices_by_module(streaming_model)

    first_reset_state = run_cycle(scnn, cycle=0)
    second_reset_state = run_cycle(scnn, cycle=1)
    cached_reset_state = run_cycle(cached_scnn, cycle=2)

    assert first_reset_state
    assert second_reset_state == first_reset_state
    assert cached_reset_state == first_reset_state

def test_single_head_backward_tile_step_rounds_down_to_internal_alignment():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = TiledForwardState()
    scnn.geometry.tile_gradient_lost = Lost(left=78, top=78, right=78, bottom=78)
    scnn.geometry.output_stride = torch.tensor([1, 1, 1])
    scnn.geometry.tile_output_shape = (1, 1, 1920, 1920)
    scnn._compute_internal_alignment = lambda: (8, 8)

    image = torch.empty(1, 3, 4000, 1920)
    grad_tensors = [torch.empty(1, 1, 4000, 1920)]

    tile_iter = scnn._prepare_backward_tile_iter_single_head(
        image=image,
        grad_tensors=grad_tensors,
        tile_height=1920,
        tile_width=1920,
    )

    y_starts = [input_y for input_y, _input_x, _sides in tile_iter]
    assert y_starts[:2] == [0, 1760]
    assert 1764 not in y_starts
    assert all(input_y % 8 == 0 and input_x % 8 == 0 for input_y, input_x, _sides in tile_iter)

def test_single_head_backward_alignment_debug_allows_edge_snapped_tiles(caplog):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = TiledForwardState()
    scnn.geometry.tile_gradient_lost = Lost(left=78, top=78, right=78, bottom=78)
    scnn.geometry.output_stride = torch.tensor([1, 1, 1])
    scnn.geometry.tile_output_shape = (1, 1, 1920, 1920)
    scnn._compute_internal_alignment = lambda: (8, 8)
    scnn.debug_backward_tile_alignment = True

    image = torch.empty(1, 3, 4022, 1920)
    grad_tensors = [torch.empty(1, 1, 4022, 1920)]

    with caplog.at_level(logging.DEBUG, logger="lightstream.core.engine._shared"):
        tile_iter = scnn._prepare_backward_tile_iter_single_head(
            image=image,
            grad_tensors=grad_tensors,
            tile_height=1920,
            tile_width=1920,
        )

    bottom_tile_y, _bottom_tile_x, bottom_tile_sides = tile_iter[-1]
    assert bottom_tile_sides.bottom
    assert bottom_tile_y % 8 != 0
    assert "valid_grad_height=1760" in caplog.text
    assert f"y={bottom_tile_y}" in caplog.text

