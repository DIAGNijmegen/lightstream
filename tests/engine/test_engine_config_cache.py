"""Data-only engine configuration and guarded CUDA replay through analytical plans."""

import logging
import math

import pytest
import torch
from torch import nn

from tests.engine.helpers import _FixtureSoftplus, _softplus_registry

from lightstream.core.engine.planning import ModelTileGeometry
from lightstream.core.engine.state import ForwardState
from lightstream.core.engine.tiled_backward import _single_head_traversal
from lightstream.core.geometry import Lost
from lightstream.core.layers import (
    ChannelLayerNorm, LayerScale, StreamingChannelLayerNorm, StreamingConv2d,
    StreamingLayerScale, StreamingMerge, StreamingUpsample2d,
)
from lightstream.core.scnn.scnn import StreamingCNN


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


@pytest.mark.cpu_safe
def test_internal_alignment_combines_input_stride_with_local_pool_stride():
    """The pool samples every 64 encoder positions, each already eight pixels apart."""
    model = nn.Sequential(nn.Conv2d(3, 3, 1, stride=8), nn.AvgPool2d(64, stride=64))
    engine = StreamingCNN(model, (1, 3, 512, 512))
    assert engine._compute_internal_alignment() == (512, 512)


@pytest.mark.cpu_safe
def test_internal_alignment_uses_lcm_not_numerical_maximum():
    class Parallel(nn.Module):
        def __init__(self):
            super().__init__()
            self.quarter = nn.Conv2d(3, 3, 1, stride=4)
            self.sixth = nn.Conv2d(3, 3, 1, stride=6)

        def forward(self, image):
            return self.quarter(image), self.sixth(image)

    engine = StreamingCNN(Parallel(), (1, 3, 24, 24))
    assert engine._compute_internal_alignment() == (12, 12)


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
    streaming_dtype, expected_autocast, expected_activation_dtype, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for precision replay")
    if streaming_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA bfloat16 is required")

    module = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=1),
        nn.Conv2d(4, 4, kernel_size=1),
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
    replay_states = []
    second = streaming.stream_module[1]
    assert isinstance(second, StreamingConv2d)
    forward = second.forward

    def observe(tile):
        replay_states.append((torch.is_autocast_enabled("cuda"), tile.dtype))
        return forward(tile)

    monkeypatch.setattr(second, "forward", observe)
    streaming.backward(image, torch.ones_like(output))

    assert replay_states
    assert all(
        state == (expected_autocast, expected_activation_dtype)
        for state in replay_states
    )


@pytest.mark.cpu_safe
def test_install_and_restore_every_supported_layer_type():
    """Install a real graph, retaining the merge, identity, aliases and model parameters."""
    class Network(nn.Sequential):
        def forward(self, x):
            value = self[4](self[3](self[2](self[1](self[0](x)))))
            return self[5](value, value)

    model = Network(
        nn.Conv2d(3, 3, 1, stride=2), ChannelLayerNorm(3), LayerScale((1, 3, 1, 1)),
        nn.Upsample(scale_factor=2, mode="nearest"), nn.Identity(), StreamingMerge("add"),
    )
    original = tuple(model)
    parameters = dict(model.named_parameters())
    engine = StreamingCNN(model, (1, 3, 12, 12))
    converted = engine.stream_module
    assert isinstance(converted[0], StreamingConv2d)
    assert isinstance(converted[1], StreamingChannelLayerNorm)
    assert isinstance(converted[2], StreamingLayerScale)
    assert isinstance(converted[3], StreamingUpsample2d)
    assert converted[4] is original[4] and converted[5] is original[5]
    assert all(p is parameters[name] for name, p in converted.named_parameters())
    restored = engine.restore_analytical()
    assert restored is model
    assert all(before is after for before, after in zip(original, restored, strict=True))
    assert type(restored[0]) is nn.Conv2d
    assert type(restored[1]) is ChannelLayerNorm
    assert type(restored[2]) is LayerScale
    assert type(restored[3]) is nn.Upsample


@pytest.mark.cpu_safe
def test_analytical_cache_preserves_dilated_conv2d_dilation():
    def model():
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=(2, 3), dilation=(2, 3), bias=False))

    shape = (1, 3, 16, 16)
    engine = StreamingCNN(model(), shape)
    plan = engine.get_tile_cache()
    warm = StreamingCNN(model(), shape, state_dict=plan, cache_only=True)
    assert not warm._analytical_cache_generated
    for current in (engine, warm):
        assert current.stream_module[0].dilation == (2, 3)
        assert current.geometry.tile_output_lost_all == [Lost(2, 3, 2, 3)]
        assert current._compute_full_output_sizes(torch.empty(1, 3, 23, 29, device="meta")) == ([23], [29])
    warm.load_tile_cache(plan)
    assert warm.stream_module[0].dilation == (2, 3)


@pytest.mark.cpu_safe
def test_backward_plan_uses_dilated_effective_kernel_for_overlap():
    def input_loss(dilation):
        module = nn.Conv2d(1, 1, 2, stride=2, dilation=dilation, bias=False)
        plan = StreamingCNN(nn.Sequential(module), (1, 1, 8, 8)).analytical_plan
        return Lost(*plan.geometry.input_dependency[1]), plan.geometry.safe_step

    def oracle(dilation):
        # Enumerate complete two-tap windows independently on one eight-pixel
        # axis. Each owned output advances the input by two pixels.
        windows = [(start, start + dilation) for start in range(0, 8, 2) if start + dilation < 8]
        first, last = windows[0][0], windows[-1][1]
        step = 2 * len(windows)
        return Lost(first, first, 7 - last, 7 - last), (step, step)

    # Dilated windows (0, 2), (2, 4), (4, 6) leave only the trailing edge unused.
    assert input_loss(1) == oracle(1) == (Lost(0, 0, 0, 0), (8, 8))
    assert input_loss(2) == oracle(2) == (Lost(0, 0, 1, 1), (6, 6))


@pytest.mark.cpu_safe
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
            statistics_on_cpu=True,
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


@pytest.mark.cuda
def test_scnn_repeated_forward_backward_cycles_and_cached_plan_reset_state():
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for cached convolution replay")
    torch.manual_seed(5)
    registry = _softplus_registry()

    def make_model():
        return nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=1, bias=True),
            _FixtureSoftplus(),
            nn.Conv2d(5, 2, kernel_size=1, bias=True),
        ).double().cuda().eval()

    source = make_model()
    source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}

    scnn = StreamingCNN(
        source,
        tile_shape=(1, 3, 4, 4),
        registry=registry,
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
        registry=registry,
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
        stream_input = (torch.rand(1, 3, 9, 11, device="cuda", dtype=torch.float64) + 0.05).requires_grad_(True)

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
        torch.testing.assert_close(streaming_model.saliency_map, reference_input.grad.cpu(), rtol=1e-4, atol=1e-5)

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


@pytest.mark.cpu_safe
def test_single_head_backward_tile_step_rounds_down_to_internal_alignment():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = ForwardState()
    scnn.geometry.tile_gradient_lost = Lost(left=78, top=78, right=78, bottom=78)
    scnn.geometry.output_stride = torch.tensor([1, 1, 1])
    scnn.geometry.tile_output_shape = (1, 1, 1920, 1920)

    image = torch.empty(1, 3, 4000, 1920, device="meta")
    grad_tensors = [torch.empty(1, 1, 4000, 1920, device="meta")]

    _, tile_iter = _single_head_traversal(
        scnn.geometry, (8, 8), image, grad_tensors, 1920, 1920,
    )

    y_starts = [input_y for input_y, _input_x, _sides in tile_iter]
    assert y_starts[:2] == [0, 1760]
    assert 1764 not in y_starts
    assert all(input_y % 8 == 0 and input_x % 8 == 0 for input_y, input_x, _sides in tile_iter)


@pytest.mark.cpu_safe
def test_single_head_backward_alignment_debug_allows_edge_snapped_tiles(caplog):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = ForwardState()
    scnn.geometry.tile_gradient_lost = Lost(left=78, top=78, right=78, bottom=78)
    scnn.geometry.output_stride = torch.tensor([1, 1, 1])
    scnn.geometry.tile_output_shape = (1, 1, 1920, 1920)
    scnn.debug_backward_tile_alignment = True

    image = torch.empty(1, 3, 4022, 1920, device="meta")
    grad_tensors = [torch.empty(1, 1, 4022, 1920, device="meta")]

    with caplog.at_level(logging.DEBUG, logger="lightstream.core.engine.tiled_backward"):
        _, tile_iter = _single_head_traversal(
            scnn.geometry, (8, 8), image, grad_tensors, 1920, 1920,
            debug=scnn.debug_backward_tile_alignment,
        )

    bottom_tile_y, _bottom_tile_x, bottom_tile_sides = tile_iter[-1]
    assert bottom_tile_sides.bottom
    assert bottom_tile_y % 8 != 0
    assert "valid_grad_height=1760" in caplog.text
    assert f"y={bottom_tile_y}" in caplog.text
