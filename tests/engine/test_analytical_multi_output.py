"""Verify mixed-stride heads and terminal reducers against untiled FP64."""

import copy

import pytest
import torch
from torch import nn

from lightstream.core.analytical_geometry import graph_cache, trace_geometry
from lightstream.core.constructor import StreamingConstructor
from lightstream.core.geometry import Lost
from lightstream.core.layers import StreamingMerge
from lightstream.core.reducers import MeanReducer


class MixedStrideHeads(nn.Module):
    """Return coarse features, upsampled detail, and a pooled prediction."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.pool = MeanReducer()

    def forward(self, image, mask=None):
        coarse = self.encoder(image)
        detail = self.upsample(coarse)
        return {"coarse": coarse, "detail": detail, "pooled": self.pool(detail, mask=mask)}


@pytest.mark.parametrize("masked", [False, True])
def test_analytical_mixed_stride_outputs_and_reducer(masked):
    torch.manual_seed(42)
    model = MixedStrideHeads().double().eval()
    cache = graph_cache(trace_geometry(model), 16, 16, report=None)
    assert [tuple(stride[-2:].tolist()) for stride in cache["output_stride_per_output"]] == [(2, 2), (1, 1), (1, 1)]
    assert cache["tile_output_lost_all"] == [Lost(1, 1, 0, 0), Lost(3, 3, 1, 1), Lost(3, 3, 1, 1)]
    assert cache["required_input_alignment"] == (2, 2)

    engine = StreamingConstructor(
        copy.deepcopy(model), tile_size=16, tile_cache=cache, cache_only=True,
        copy_to_gpu=False, normalize_on_gpu=False, verbose=False,
    ).prepare_streaming_model()
    image = torch.randn(1, 3, 26, 34, dtype=torch.float64, requires_grad=True)
    tiled_image = image.detach().clone().requires_grad_()
    mask = None
    if masked:
        mask = torch.zeros(26, 34, dtype=torch.bool)
        mask[4:22, 6:30] = True
    expected = model(image, mask=mask)
    actual = engine(tiled_image, mask=mask)
    assert len(engine._forward_state.tiles) > 1
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-10, atol=1e-11)

    gradients = {key: torch.randn_like(value) for key, value in expected.items()}
    torch.autograd.backward(tuple(expected.values()), tuple(gradients.values()))
    engine.backward(tiled_image, gradients, mask=mask)
    torch.testing.assert_close(tiled_image.grad, image.grad, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(engine.stream_module.encoder.weight.grad, model.encoder.weight.grad,
                               rtol=1e-10, atol=1e-11)


class ResampledGate(nn.Module):
    """Combine a strided feature grid with a gate sampled through average pooling."""

    def __init__(self, wrapped):
        super().__init__()
        self.shallow = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.deep = nn.Conv2d(4, 4, 3, stride=2, padding=1)
        self.pool = nn.AvgPool2d(2)
        self.resize_gate = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.resize_output = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.merge = StreamingMerge("multiply")
        self.wrapped = wrapped
        self.register_buffer("fusion_weights", torch.tensor([1.0]))

    def forward(self, image):
        shallow = self.shallow(image)
        deep = self.deep(shallow)
        gate = self.resize_gate(self.pool(deep).sigmoid())
        rectified = self.merge(shallow, gate) if self.wrapped else shallow * gate
        fused = sum(self.fusion_weights[index] * value
                    for index, value in enumerate((self.resize_output(rectified.sigmoid()),)))
        return rectified, deep, fused.logit(eps=1e-6)


def test_analytical_resampled_gate_module_and_operator_match():
    torch.manual_seed(42)
    model = ResampledGate(wrapped=True).double().eval()
    cache = graph_cache(trace_geometry(model), 32, 32, report=None)
    raw = graph_cache(trace_geometry(ResampledGate(wrapped=False).eval()), 32, 32, report=None)
    for field in ("tile_output_lost_all", "tile_gradient_lost", "analytical_input_dependency_lost"):
        assert cache[field] == raw[field]
    torch.testing.assert_close(cache["output_stride_per_output"], raw["output_stride_per_output"])
    assert cache["required_input_alignment"] == (8, 8)

    engine = StreamingConstructor(
        copy.deepcopy(model), tile_size=32, tile_cache=cache, cache_only=True,
        copy_to_gpu=False, normalize_on_gpu=False, verbose=False,
    ).prepare_streaming_model()
    image = torch.randn(1, 3, 48, 56, dtype=torch.float64, requires_grad=True)
    tiled_image = image.detach().clone().requires_grad_()
    expected, actual = model(image), engine(tiled_image)
    assert len(engine._forward_state.tiles) > 1
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
    gradients = tuple(torch.randn_like(value) for value in expected)
    torch.autograd.backward(expected, gradients)
    engine.backward(tiled_image, gradients)
    torch.testing.assert_close(tiled_image.grad, image.grad, rtol=1e-10, atol=1e-11)
    for (name, direct), (tiled_name, parameter) in zip(model.named_parameters(), engine.stream_module.named_parameters()):
        assert name == tiled_name
        torch.testing.assert_close(parameter.grad, direct.grad, rtol=1e-10, atol=1e-11)
