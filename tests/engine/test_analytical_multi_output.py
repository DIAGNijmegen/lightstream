"""Verify mixed-stride heads and terminal reducers against untiled FP64."""

import pytest
import torch
from torch import nn

from lightstream.core.analytical_geometry import graph_cache, trace_geometry
from lightstream.core.geometry import Lost
from lightstream.core.layers import StreamingMerge
from lightstream.core.reducers import MeanReducer
from tests.equivalence.engine_reference import compare_tiles


pytestmark = pytest.mark.cuda


@pytest.fixture
def gpu():
    """Require CUDA before building either the installed model or the untiled oracle."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for mixed-grid parity")
    torch.manual_seed(42)
    return {"device": torch.device("cuda"), "dtype": torch.float64}


class MixedStrideHeads(nn.Module):
    """Return coarse features, upsampled detail, and a pooled prediction."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.pool = MeanReducer(accumulator_dtype=torch.float64)

    def reference(self, image, mask=None):
        """Use a native spatial mean independent of reducer statistics and replay."""
        coarse = self.encoder(image)
        detail = self.upsample(coarse)
        selected = detail.flatten(2) if mask is None else detail[:, :, mask]
        prediction = selected.mean(dim=-1, keepdim=True).unsqueeze(-1)
        return {"coarse": coarse, "detail": detail, "pooled": prediction}

    def forward(self, image, mask=None):
        coarse = self.encoder(image)
        detail = self.upsample(coarse)
        return {"coarse": coarse, "detail": detail, "pooled": self.pool(detail, mask=mask)}


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("height,width,sizes", [
    (10, 12, (16, 20)), (18, 22, (16, 20)), (26, 34, (16, 20)),
    (32, 32, (16,)), (42, 50, (16, 20)),
])
def test_analytical_mixed_stride_outputs_and_reducer(gpu, masked, height, width, sizes):
    """Expose three distinct public paths while pooling only the detail grid."""
    model = MixedStrideHeads().to(**gpu).eval()
    image = torch.randn(1, 3, height, width, **gpu)
    mask = None
    if masked:
        mask = torch.zeros(height, width, dtype=torch.bool, device=image.device)
        mask[4:-4, 6:-4] = True
        if (height, width) != (26, 34):
            mask[::5, ::3] = True

    if (height, width) == (26, 34):
        cache = graph_cache(trace_geometry(model), 16, 16, report=None)
        assert [tuple(stride[-2:].tolist()) for stride in cache["output_stride_per_output"]] == [(2, 2), (1, 1), (1, 1)]
        assert cache["tile_output_lost_all"] == [Lost(1, 1, 0, 0), Lost(3, 3, 1, 1), Lost(3, 3, 1, 1)]
        assert cache["required_input_alignment"] == (2, 2)

    def check_heads(engine, actual):
        assert tuple(actual) == ("coarse", "detail", "pooled")
        assert tuple(engine.named_output_strides.items()) == (
            ("coarse", (2, 2)), ("detail", (1, 1)), ("pooled", (1, 1)),
        )
        assert engine.output_strides == ((2, 2), (1, 1), (1, 1))
        assert list(engine.geometry.tile_output_lost_all) == [
            Lost(1, 1, 0, 0), Lost(3, 3, 1, 1), Lost(3, 3, 1, 1),
        ]
        assert engine.required_input_alignment == (2, 2)
        assert tuple(engine._forward_state.reducer_head_map) == (2,)
        if height > engine.tile_shape[-2]:
            assert len(engine._forward_state.tiles) > 1

    compare_tiles(
        model, image, sizes, mask=mask, check_heads=check_heads,
        native_forward=model.reference, strict_sizes=(16,),
    )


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


def test_analytical_resampled_gate_module_and_operator_match(gpu):
    """Compare wrapper geometry and all three differentiable gate outputs."""
    torch.manual_seed(42)
    model = ResampledGate(wrapped=True).to(**gpu).eval()
    cache = graph_cache(trace_geometry(model), 32, 32, report=None)
    raw = graph_cache(trace_geometry(ResampledGate(wrapped=False).to(**gpu).eval()), 32, 32, report=None)
    for field in ("tile_output_lost_all", "tile_gradient_lost", "analytical_input_dependency_lost"):
        assert cache[field] == raw[field]
    torch.testing.assert_close(cache["output_stride_per_output"], raw["output_stride_per_output"])
    assert cache["required_input_alignment"] == (8, 8)

    image = torch.randn(1, 3, 48, 56, **gpu)

    def check_gate(engine, actual):
        assert engine.required_input_alignment == (8, 8)
        assert len(engine._forward_state.tiles) > 1
        assert type(actual) is tuple and len(actual) == 3

    compare_tiles(model, image, (32,), check_heads=check_gate, strict_sizes=(32,))
