"""Owner-only TestNet saliency diagnostics on shifted CUDA tiles."""

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.defaults import production_registry
from lightstream.models.testnet.testnet import testnet as build_testnet


class _FixtureTanh(nn.Tanh):
    """Retain the native tanh forward and identify its stateless configuration."""

    def cache_fingerprint(self):
        return {"version": 1}


def _diagnostic_model(device, dtype):
    """Describe only the gated branch in this fixture's private registry."""
    with torch.device(device):
        model = build_testnet().to(device=device, dtype=dtype)
    gate = model[-1].att_net.tanh_branch
    assert type(gate[1]) is nn.Tanh
    gate[1] = _FixtureTanh()
    registry = production_registry()
    registry.register_module(_FixtureTanh, geometry=PointwiseGeometry(), leaf=True)
    assert production_registry().resolve_module(_FixtureTanh) is None
    return model, registry


def _legacy_crop_gap(records, tile_size):
    """Locate columns unreachable under the historical first-convolution crop."""
    origins = sorted({record["input_loc"]["x"] for record in records})
    # Start with all 116 pooled positions. The old full-window rule doubled
    # the retained interval at each pool and trimmed two positions per side
    # through each valid Conv3. At the first convolution's 958-wide output
    # this left [26, 928). Its 26/30 borders were applied to the tile input.
    left_stop = origins[0] + tile_size - 30
    right_start = origins[1] + 26
    assert (left_stop, right_start) == (930, 954)
    return slice(left_stop, right_start)


@pytest.mark.cuda
@pytest.mark.cuda_integration
def test_testnet_raw_saliency_candidate_characterizes_later_stage_regressions(tmp_path):
    """Characterize the TestNet result before extending this to ResNet and SSHR."""
    if not torch.cuda.is_available():
        pytest.fail("The full TestNet saliency diagnostic requires CUDA")
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float64
    rtol, atol = 1e-7, 1e-9

    # These are deliberately the dimensions used by compare_grad_testnet.py,
    # rather than a reduced unit-test proxy: shifted final tiles are part of
    # the diagnostic result being locked down here.
    tile_size = 960
    input_size = 3520
    image = torch.rand((1, 3, input_size, input_size), device=device, dtype=dtype)
    model, registry = _diagnostic_model(device, dtype)
    scnn = prepare_streaming(
        model,
        registry=registry,
        tile_size=tile_size,
        verbose=False,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        statistics_on_cpu=False,
        saliency=True,
        diagnose_saliency_assembly=True,
        tile_cache_path=tmp_path / "testnet_saliency_tile_cache",
    ).to(device=device, dtype=dtype)
    scnn.device = device
    scnn.dtype = dtype
    scnn.mean = scnn.mean.to(device=device, dtype=dtype)
    scnn.std = scnn.std.to(device=device, dtype=dtype)
    for module in scnn.stream_module.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    streamed_output = scnn(image)
    if not isinstance(streamed_output, torch.Tensor):
        assert len(streamed_output) == 1
        streamed_output = streamed_output[0]
    streamed_output = streamed_output.detach().requires_grad_()
    target = torch.tensor(50.0, device=device, dtype=dtype)
    loss = nn.MSELoss()(torch.sigmoid(streamed_output.mean()), target)
    (output_gradient,) = torch.autograd.grad(loss, streamed_output)
    scnn.backward(image, output_gradient.detach())

    candidates = scnn.saliency_diagnostic_maps
    records = scnn.saliency_diagnostic_records
    final_origin = input_size - tile_size
    assert any(record["input_loc"] == {"y": final_origin, "x": final_origin} for record in records)
    assert torch.equal(scnn.saliency_map, candidates["raw"])
    scnn.disable()
    reference_input = image.detach().clone().requires_grad_(True)
    reference_output = scnn.stream_module(reference_input)
    torch.autograd.backward(reference_output, output_gradient.detach())
    reference = reference_input.grad.detach().cpu()

    raw = candidates["raw"].to(dtype=dtype)
    cropped = candidates["grad_lost"].to(dtype=dtype)
    owned = candidates["ownership"].to(dtype=dtype)
    reference_support = reference.ne(0)

    raw_support = raw.ne(0)
    assert not (reference_support & ~raw_support).any()
    assert not (raw_support & ~reference_support).any()
    torch.testing.assert_close(raw, reference, rtol=rtol, atol=atol)

    # The 116 retained outputs reach first-convolution positions [0, 956).
    # Its three taps extend input support to [0, 958), so the analytical
    # two-pixel trailing crop discards only zeros on interior tile edges.
    expected_crop = {"top": 0, "left": 0, "bottom": 2, "right": 2}
    assert all(record["grad_lost"] == expected_crop for record in records)
    assert all(record["raw_nonzero"] == record["post_grad_lost_nonzero"] for record in records)
    assert torch.equal(cropped, raw)
    torch.testing.assert_close(cropped, reference, rtol=rtol, atol=atol)

    # The historical crop leaves a seam that no tile can write. Its gradient
    # there is exactly zero regardless of the per-tile values or overlap sums.
    strip = reference[..., _legacy_crop_gap(records, tile_size)]
    legacy_error = (torch.zeros_like(strip) - strip).abs()
    legacy_tolerance = atol + rtol * strip.abs()
    assert (legacy_error > legacy_tolerance).any()

    # Ownership selection is a separate, later diagnostic: it removes support
    # that was still present after the side-aware grad_lost crop. Avoid locking
    # down its current count, which can vary with supported PyTorch versions.
    cropped_support = cropped.ne(0)
    owned_support = owned.ne(0)
    additional_missing_support = reference_support & cropped_support & ~owned_support
    assert additional_missing_support.any()
