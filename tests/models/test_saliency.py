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


def _assert_ownership_loss(reference, owned, cropped_counts, owned_counts, *, rtol, atol):
    """Locate native FP64 errors at sites that lost a nonzero gradient contribution."""
    discarded_sites = 0
    mismatched_sites = 0
    # Work in short row bands to avoid new image-sized masks or FP64 errors.
    for y in range(0, reference.shape[-2], 64):
        band = (..., slice(y, y + 64), slice(None))
        expected, actual = reference[band], owned[band]
        before, after = cropped_counts[band], owned_counts[band]
        assert (after >= 0).all() and (after <= before).all(), f"invalid counts near row {y}"
        assert torch.isfinite(actual).all(), f"nonfinite ownership gradient near row {y}"
        discarded = after < before
        error = (actual - expected).abs()
        exceeds = error > atol + rtol * expected.abs()
        assert not (exceeds & ~discarded).any(), f"unexplained ownership error near row {y}"
        discarded_sites += int(discarded.sum())
        mismatched_sites += int((exceeds & discarded).sum())

    assert discarded_sites > 0, "ownership discarded no nonzero writes"
    assert mismatched_sites > 0, f"all {discarded_sites} affected sites matched the native gradient"


def _assert_testnet_crop(records, tile_size, input_size, reference_support):
    """Derive the dependency envelope from the native network in input pixels."""
    # Each valid Conv3, Conv3, Pool2 block grows the receptive field by
    # (2 + 2 + 1) times its incoming step and doubles the outgoing step.
    step = 2 ** 3
    field = 1 + (2 + 2 + 1) * (1 + 2 + 4)
    tile_queries = 1 + (tile_size - field) // step
    image_queries = 1 + (input_size - field) // step
    tile_span = (tile_queries - 1) * step + field
    image_span = (image_queries - 1) * step + field
    assert (tile_queries, tile_span) == (116, 956)
    assert (image_queries, image_span) == (436, 3516)

    # The first Conv3 uses three input pixels for each of its 958 outputs.
    # The first 954 outputs cover [0, 956), leaving four unused on both grids.
    trailing = tile_size - tile_span
    expected_crop = {"top": 0, "left": 0, "bottom": trailing, "right": trailing}
    assert not reference_support[..., image_span:, :].any()
    assert not reference_support[..., :, image_span:].any()

    final = input_size - tile_size
    origins = set()
    for index, record in enumerate(records):
        location = record["input_loc"]
        sides = record["sides"]
        y, x = location["y"], location["x"]
        origins.add((y, x))
        actual = record["grad_lost"]
        assert actual == expected_crop, (
            f"record {index}: grad_lost={actual}, expected={expected_crop}, "
            f"input_loc={location}, sides={sides}"
        )
        # The recorded loss is intrinsic. Only the projected write restores
        # the full extent on axes touching the true bottom or right border.
        assert sides["bottom"] == (y == final) and sides["right"] == (x == final)
        bottom = input_size if y == final else y + tile_span
        right = input_size if x == final else x + tile_span
        assert record["candidate_destination_slices"]["grad_lost"] == (y, x, bottom, right)

    interior = tile_queries * step
    assert {(0, 0), (interior, interior), (0, final), (final, final)} <= origins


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
    # Count maps are optional CPU int32 buffers. Pin both stages before disable
    # releases the engine's references. These counts precede overlap summation.
    counts = scnn.saliency_diagnostic_write_count_maps
    for name in ("raw", "grad_lost", "ownership"):
        assert counts[name] is not None, f"missing {name} saliency write counts"
        assert counts[name].dtype == torch.int32 and counts[name].device.type == "cpu"
        assert counts[name].shape == image.shape
    cropped_counts, owned_counts = counts["grad_lost"], counts["ownership"]
    assert torch.equal(counts["raw"], cropped_counts)
    del counts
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

    _assert_testnet_crop(records, tile_size, input_size, reference_support)
    assert all(record["raw_nonzero"] == record["post_grad_lost_nonzero"] for record in records)
    assert torch.equal(cropped, raw)
    torch.testing.assert_close(cropped, reference, rtol=rtol, atol=atol)

    # The historical crop leaves a seam that no tile can write. Its gradient
    # there is exactly zero regardless of the per-tile values or overlap sums.
    strip = reference[..., _legacy_crop_gap(records, tile_size)]
    legacy_error = (torch.zeros_like(strip) - strip).abs()
    legacy_tolerance = atol + rtol * strip.abs()
    assert (legacy_error > legacy_tolerance).any()

    # A previous nonzero write can keep support intact even when another
    # tile's contribution is lost. Count writes before the overlap sum.
    _assert_ownership_loss(
        reference, owned, cropped_counts, owned_counts, rtol=rtol, atol=atol
    )
