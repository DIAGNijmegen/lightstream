import torch.nn as nn
from lightstream.core.reducers import MeanReducer
from tests.engine.helpers import AllReducerHeadsNet, _make_streaming

from lightstream.core.engine.assembly import _resize_nearest_bool_mask
import pytest
import torch

class DownsampledReducerNet(nn.Module):
    def __init__(self, mask_resize: bool = False):
        super().__init__()
        self.down = nn.Conv2d(3, 4, kernel_size=3, stride=2, padding=1, bias=False)
        self.reducer = MeanReducer(mask_resize=mask_resize)

    def forward(self, x, mask: torch.Tensor | None = None):
        feat = self.down(x)
        return self.reducer(feat, mask=mask)
class MultiResolutionReducerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.half_conv = nn.Conv2d(3, 4, kernel_size=3, stride=2, padding=1, bias=False)
        self.quarter = nn.Conv2d(3, 5, kernel_size=3, stride=4, padding=1, bias=False)
        self.half_reducer = MeanReducer(mask_resize=True)
        self.quarter_reducer = MeanReducer(mask_resize=True)

    def forward(self, x):
        return self.half_reducer(self.half_conv(x)), self.quarter_reducer(self.quarter(x))

@pytest.mark.cpu_safe
@pytest.mark.parametrize(
    ("source_shape", "target_shape"),
    [
        ((9, 13), (4, 6)),       # downsample, non-integer ratio
        ((3, 5), (8, 12)),       # upsample, non-integer ratio
        ((8, 12), (4, 3)),       # exact integer ratios
        ((7, 11), (13, 17)),     # odd dimensions
        ((1, 9), (7, 1)),        # one-pixel source/target dimensions
        ((9, 1), (1, 8)),
    ],
)
def test_resize_nearest_bool_mask_matches_interpolate_for_all_chunk_sizes(source_shape, target_shape):
    source = (torch.arange(source_shape[0] * source_shape[1]).reshape(source_shape) % 3 == 0)
    expected = torch.nn.functional.interpolate(
        source[None, None].float(), size=target_shape, mode="nearest"
    )[0, 0].bool()

    results = [
        _resize_nearest_bool_mask(source, *target_shape, rows_per_chunk=chunk_size)
        for chunk_size in (1, 4, target_shape[0] + 3)
    ]
    assert all(torch.equal(result, expected) for result in results)
    assert all(torch.equal(result, results[0]) for result in results[1:])

@pytest.mark.cpu_safe
def test_resize_nearest_bool_mask_chunked_path_never_uses_float_interpolation(monkeypatch):
    source = torch.rand(17, 19) > 0.5

    def forbidden_interpolate(*args, **kwargs):
        raise AssertionError("boolean mask resize must not call float interpolation")

    monkeypatch.setattr(torch.nn.functional, "interpolate", forbidden_interpolate)
    resized = _resize_nearest_bool_mask(source, 31, 37, rows_per_chunk=3)
    assert resized.shape == (31, 37)
    assert resized.dtype == torch.bool


@pytest.fixture
def gpu():
    """Require CUDA before building the native feature maps."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for reducer mask integration")


@pytest.mark.cuda
def test_streaming_engine_input_resolution_mask_for_input_resolution_reducer(gpu):
    torch.manual_seed(115)
    model = AllReducerHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 8, 10, device="cuda", dtype=torch.float64)
    mask = ((torch.arange(8, device="cuda")[:, None] + 2 * torch.arange(10, device="cuda")[None, :]) % 4 != 0).to(torch.float32)

    with torch.no_grad():
        feat = model.backbone(image)
        expected_sum = model.sum_head[1](model.sum_head[0](feat), mask=mask.to(torch.bool))
        expected_mean = model.mean_head[1](model.mean_head[0](feat), mask=mask.to(torch.bool))

    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        streamed_sum, streamed_mean = scnn.forward(image, mask=mask)

    assert torch.allclose(streamed_sum, expected_sum, atol=1e-11, rtol=1e-9)
    assert torch.allclose(streamed_mean, expected_mean, atol=1e-11, rtol=1e-9)

@pytest.mark.cuda
def test_streaming_engine_downsampled_reducer_mask_matches_reduced_feature_map(gpu):
    torch.manual_seed(117)
    model = DownsampledReducerNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)
    mask = (torch.arange(5, device="cuda")[:, None] + torch.arange(6, device="cuda")[None, :]) % 2 == 0

    with torch.no_grad():
        expected = model(image, mask=mask)

    scnn = _make_streaming(model, tile_size=5)
    with torch.no_grad():
        streamed = scnn.forward(image, mask=mask)

    assert torch.allclose(streamed, expected, atol=1e-11, rtol=1e-9)

@pytest.mark.cuda
def test_streaming_engine_downsampled_reducer_resizes_input_domain_mask(gpu):
    torch.manual_seed(118)
    model = DownsampledReducerNet(mask_resize=True).double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)
    mask = (torch.arange(9, device="cuda")[:, None] + torch.arange(11, device="cuda")[None, :]) % 3 != 0

    with torch.no_grad():
        features = model.down(image)
        resized_mask = torch.nn.functional.interpolate(
            mask[None, None].to(torch.float32),
            size=features.shape[-2:],
            mode="nearest",
        ).to(torch.bool)[0, 0]
        expected = model.reducer(features, mask=resized_mask)

    scnn = _make_streaming(model, tile_size=5)
    with torch.no_grad():
        streamed = scnn.forward(image, mask=mask)

    assert torch.allclose(streamed, expected, atol=1e-11, rtol=1e-9)

@pytest.mark.cuda
def test_streaming_engine_multi_head_masks_are_resized_in_each_reducer_output_domain(gpu):
    torch.manual_seed(120)
    model = MultiResolutionReducerNet().double().cuda().eval()
    image = torch.randn(1, 3, 17, 19, device="cuda", dtype=torch.float64)
    mask = (torch.arange(17, device="cuda")[:, None] + 2 * torch.arange(19, device="cuda")[None, :]) % 5 != 0
    scnn = _make_streaming(model, tile_size=9)

    with torch.no_grad():
        scnn.forward(image, mask=mask)

    assert len(scnn._forward_state.prepared_reducer_domain_masks) == 2
    for head_idx, reducer in scnn._forward_state.reducer_head_map.items():
        prepared = scnn._assembly()._get_prepared_reducer_domain_mask(head_idx)
        target_shape = (
            scnn._forward_state.output_heights[head_idx],
            scnn._forward_state.output_widths[head_idx],
        )
        expected = torch.nn.functional.interpolate(
            mask[None, None].float(), size=target_shape, mode="nearest"
        )[0, 0].bool()
        assert prepared.shape == target_shape
        assert torch.equal(prepared, expected)

@pytest.mark.cuda
def test_streaming_engine_too_small_reducer_mask_fails_at_reducer_slice_site(gpu):
    torch.manual_seed(119)
    model = DownsampledReducerNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)
    mask = torch.ones((4, 6), dtype=torch.bool, device="cuda")

    scnn = _make_streaming(model, tile_size=5)
    with pytest.raises(ValueError, match="mask.*spatial"):
        with torch.no_grad():
            scnn.forward(image, mask=mask)
