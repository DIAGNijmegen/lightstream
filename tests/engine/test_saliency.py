from types import SimpleNamespace

from lightstream import prepare_streaming
from lightstream.core.geometry import Box, Lost, Sides
from lightstream.core.engine.saliency import InputSaliency, _Diagnostics, capture_input_gradient
import copy
import torch.nn as nn
import pytest
from tests.engine.helpers import _FixtureSoftplus, _softplus_registry
import torch


@pytest.fixture
def gpu():
    """Require CUDA for both stream preparation and the native saliency oracle."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for saliency integration")
    return {"device": torch.device("cuda"), "dtype": torch.float64}


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("saliency", "diagnose_saliency_assembly", "expect_saliency", "expect_diagnostics"),
    [
        (False, False, False, False),
        (True, False, True, False),
        (True, True, True, True),
        (False, True, False, False),
    ],
)
def test_saliency_diagnostic_state_is_opt_in(
    gpu, saliency, diagnose_saliency_assembly, expect_saliency, expect_diagnostics
):
    scnn = prepare_streaming(
        torch.nn.Sequential(torch.nn.Conv2d(3, 2, kernel_size=3, padding=1)).to(**gpu).eval(),
        tile_size=4, verbose=False,
        saliency=saliency,
        diagnose_saliency_assembly=diagnose_saliency_assembly,
        copy_to_gpu=False,
        statistics_on_cpu=False, normalize_on_gpu=False,
    )

    scnn(torch.rand(1, 3, 4, 4, **gpu))

    assert hasattr(scnn, "saliency_map") is expect_saliency
    for name in (
        "saliency_coverage_map",
        "saliency_nonzero_coverage_map",
        "saliency_diagnostic_maps",
        "saliency_diagnostic_write_count_maps",
        "saliency_diagnostic_records",
        "_saliency_diagnostic_destination_coverage",
    ):
        assert hasattr(scnn, name) is expect_diagnostics


@pytest.mark.cuda
def test_saliency_backward_matches_reference_for_shifted_boundary_tiles(gpu):
    """Production replay preserves input and parameter gradients at shifted edges."""
    torch.manual_seed(94)
    rtol, atol = 1e-7, 1e-9
    tile_height, tile_width = 8, 8
    image_height, image_width = 11, 13

    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        _FixtureSoftplus(),
        nn.Conv2d(4, 2, kernel_size=3, padding=1),
    ).to(**gpu).eval()
    reference = copy.deepcopy(model)
    registry = _softplus_registry()
    scnn = prepare_streaming(
        model, tile_size=tile_height, verbose=False, registry=registry,
        deterministic=True,
        saliency=True,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
    )
    image = torch.randn(1, 3, image_height, image_width, **gpu)

    streamed_output = scnn(image)
    safe_height, safe_width = scnn.inspect_image(tuple(image.shape)).step
    assert image_height % safe_height
    assert image_width % safe_width

    tile_starts = [(y, x) for y, x, _ in scnn._forward_state.tiles]
    final_row_start = image_height - tile_height
    final_column_start = image_width - tile_width
    assert final_row_start % safe_height
    assert final_column_start % safe_width
    assert any(y == final_row_start for y, _ in tile_starts)
    assert any(x == final_column_start for _, x in tile_starts)

    output_gradient = torch.randn_like(streamed_output)
    scnn.backward(image, output_gradient)

    reference_input = image.detach().clone().requires_grad_(True)
    reference_output = reference(reference_input)
    torch.autograd.backward(reference_output, output_gradient)
    assert reference_input.grad is not None
    reference_saliency = reference_input.grad.cpu()

    tolerance = atol + rtol * reference_saliency.abs()
    reference_support = reference_saliency.abs() > tolerance
    production_support = scnn.saliency_map.abs() > tolerance

    # Keep these checks ordered from missing support, through excess support and
    # complete numeric parity, to the independent parameter-gradient contract.
    assert not (reference_support & ~production_support).any()
    assert not (production_support & ~reference_support).any()
    torch.testing.assert_close(scnn.saliency_map, reference_saliency, rtol=rtol, atol=atol)

    streaming_parameters = dict(scnn.stream_module.named_parameters())
    reference_parameters = dict(reference.named_parameters())
    assert streaming_parameters.keys() == reference_parameters.keys()
    for name, reference_parameter in reference_parameters.items():
        assert streaming_parameters[name].grad is not None, name
        assert reference_parameter.grad is not None, name
        torch.testing.assert_close(
            streaming_parameters[name].grad,
            reference_parameter.grad,
            rtol=rtol,
            atol=atol,
            msg=lambda message, name=name: f"{name}: {message}",
        )


@pytest.mark.cpu_safe
def test_saliency_hook_adds_overlapping_input_gradient_contributions():
    """The active accumulator adds overlapping input gradient contributions."""
    scnn = SimpleNamespace()
    scnn.saliency_map = torch.zeros(1, 3, 4, 7, dtype=torch.double)
    scnn.saliency_coverage_map = torch.zeros_like(scnn.saliency_map, dtype=torch.bool)
    scnn.saliency_nonzero_coverage_map = torch.zeros_like(scnn.saliency_map, dtype=torch.bool)

    expected = torch.zeros_like(scnn.saliency_map)
    capture = InputSaliency(scnn.saliency_map, scnn.saliency_coverage_map, scnn.saliency_nonzero_coverage_map)

    contributions = (
        (1.0, (0, 0)),
        (2.0, (0, 3)),
    )
    for value, (input_y, input_x) in contributions:
        location = Box(input_y, 4, input_x, 4, Sides(False, False, False, False))
        tile_gradient = torch.full((1, 3, 4, 4), value, dtype=torch.double)
        capture.add(location, tile_gradient)
        expected[
            :, :, input_y : input_y + tile_gradient.shape[-2],
            input_x : input_x + tile_gradient.shape[-1],
        ] += tile_gradient

    assert scnn.saliency_map[0, 0, 0, 3].item() == 3
    torch.testing.assert_close(scnn.saliency_map, expected, rtol=0, atol=0)


@pytest.mark.cpu_safe
def test_saliency_coverage_distinguishes_zero_write_from_unvisited_coordinate():
    scnn = SimpleNamespace()
    scnn.saliency_map = torch.zeros(1, 3, 4, 5, dtype=torch.double)
    scnn.saliency_coverage_map = torch.zeros_like(scnn.saliency_map, dtype=torch.bool)
    scnn.saliency_nonzero_coverage_map = torch.zeros_like(scnn.saliency_map, dtype=torch.bool)

    location = Box(0, 4, 0, 4, Sides(True, True, False, True))
    tile_gradient = torch.zeros(1, 3, 4, 4, dtype=torch.double)
    tile_gradient[..., 1, 2] = 1

    capture = InputSaliency(scnn.saliency_map, scnn.saliency_coverage_map, scnn.saliency_nonzero_coverage_map)
    capture.add(location, tile_gradient)

    assert scnn.saliency_coverage_map[..., :4].all()
    assert not scnn.saliency_coverage_map[..., 4].any()
    torch.testing.assert_close(scnn.saliency_nonzero_coverage_map, scnn.saliency_map.ne(0))


@pytest.mark.cpu_safe
def test_saliency_raw_placement_uses_input_coordinates_for_strided_first_conv():
    scnn = _diagnostic_buffers(12, 13, dtype=torch.float64)
    layer = SimpleNamespace(
        stride=2, output_stride=(1, 1, 1), grad_lost=Lost(0, 0, 0, 0),
        input_loc=Box(3, 4, 5, 6, Sides(False, False, True, True)),
    )
    scnn.saliency_old_indices = Box(1, 0, 2, 0, None)
    raw = torch.arange(72, dtype=torch.double).reshape(1, 3, 4, 6)
    _capture_diagnostic(scnn, layer, raw, torch.ones(1, 2, 2, 3, dtype=torch.double))

    expected = torch.zeros_like(scnn.saliency_map)
    expected[:, :, 3:7, 5:11] = raw
    torch.testing.assert_close(scnn.saliency_map, expected, rtol=0, atol=0)
    assert scnn.saliency_coverage_map[:, :, 3:7, 5:11].all()
    record = scnn.saliency_diagnostic_records[0]
    assert record["stride"][-2:] == (2, 2)
    assert record["candidate_destination_slices"]["raw"] == (3, 5, 7, 11)


def _diagnostic_buffers(height, width, dtype=torch.float32):
    """Allocate the active capture and its optional diagnostic buffers."""
    scnn = SimpleNamespace()
    scnn.diagnose_saliency_assembly = True
    scnn.saliency_map = torch.zeros(1, 3, height, width, dtype=dtype)
    scnn.saliency_coverage_map = torch.zeros_like(scnn.saliency_map, dtype=torch.bool)
    scnn.saliency_nonzero_coverage_map = torch.zeros_like(scnn.saliency_map, dtype=torch.bool)
    scnn.saliency_diagnostic_records = []
    scnn.saliency_diagnostic_maps = {
        name: torch.zeros_like(scnn.saliency_map)
        for name in ("raw", "grad_lost", "ownership", "production")
    }
    scnn.saliency_diagnostic_write_count_maps = {
        name: torch.zeros_like(scnn.saliency_map, dtype=torch.int32)
        for name in ("raw", "grad_lost", "ownership")
    }
    scnn._saliency_diagnostic_destination_coverage = torch.zeros(height, width, dtype=torch.bool)
    scnn.capture = InputSaliency(
        scnn.saliency_map, scnn.saliency_coverage_map, scnn.saliency_nonzero_coverage_map,
        _Diagnostics(
            scnn.saliency_diagnostic_maps, scnn.saliency_diagnostic_write_count_maps,
            scnn.saliency_diagnostic_records, scnn._saliency_diagnostic_destination_coverage,
        ),
    )
    return scnn


def _capture_diagnostic(scnn, layer, gradient, output_gradient):
    """Capture a tile VJP and the observed convolution output shape."""
    layer.seen_indices = scnn.saliency_old_indices
    with capture_input_gradient(scnn.capture, gradient, layer.input_loc, layer) as tile:
        scnn.capture.probe.observe((tile,), (output_gradient,))
        tile.backward(gradient)


@pytest.mark.cpu_safe
def test_saliency_ownership_discards_nonzero_writes_with_and_without_support_loss():
    """First-claim cropping can hide a whole value or just one of its addends."""
    scnn = _diagnostic_buffers(1, 6, dtype=torch.float64)
    layer = SimpleNamespace(
        in_channels=3, stride=1, output_stride=(1, 1, 1), grad_lost=Lost(0, 0, 0, 0)
    )

    def row(values, dtype=torch.float64):
        return torch.tensor(values, dtype=dtype).view(1, 1, 1, -1).expand(1, 3, 1, -1)

    # The second window overlaps columns 2 and 3. Their previous values are
    # zero and two respectively. Both receive a nonzero second contribution.
    output_grad = torch.ones(1, 2, 1, 4, dtype=torch.float64)
    for x, values in ((0, [1, 0, 0, 2]), (2, [3, 5, 11, 0])):
        layer.input_loc = Box(0, 1, x, 4, Sides(x == 0, True, x == 2, True))
        scnn.saliency_old_indices = Box(0, 0, 0, 0, None) if x == 0 else Box(0, 1, 4, 0, None)
        _capture_diagnostic(scnn, layer, row(values), output_grad)

    maps = scnn.saliency_diagnostic_maps
    counts = scnn.saliency_diagnostic_write_count_maps
    reference = row([1, 0, 3, 7, 11, 0])
    for name in ("raw", "grad_lost", "production"):
        assert torch.equal(maps[name], reference)
    assert torch.equal(scnn.saliency_map, reference)
    assert torch.equal(counts["raw"], row([1, 0, 1, 2, 1, 0], torch.int32))
    assert torch.equal(counts["grad_lost"], counts["raw"])
    assert torch.equal(counts["ownership"], row([1, 0, 0, 1, 1, 0], torch.int32))
    assert torch.equal(maps["ownership"], row([1, 0, 0, 2, 11, 0]))

    additional_missing_support = reference.ne(0) & maps["grad_lost"].ne(0) & maps["ownership"].eq(0)
    assert additional_missing_support.any()
    assert torch.equal(additional_missing_support, row([0, 0, 1, 0, 0, 0], torch.bool))
    assert maps["ownership"][..., 3].eq(2).all() and reference[..., 3].eq(7).all()


@pytest.mark.cpu_safe
def test_saliency_diagnostics_capture_stages_without_changing_production_map():
    scnn = _diagnostic_buffers(6, 6)

    input_conv = SimpleNamespace(in_channels=3, stride=1)
    input_conv.grad_lost = Lost(1, 1, 1, 1)
    input_conv.output_stride = torch.tensor([1, 1, 1])
    input_conv.input_loc = Box(0, 6, 0, 6, Sides(True, True, False, False))
    scnn.saliency_old_indices = Box(0, 0, 0, 0, None)
    raw = torch.ones(1, 3, 6, 6)

    _capture_diagnostic(scnn, input_conv, raw, torch.ones(1, 2, 6, 6))

    record = scnn.saliency_diagnostic_records[0]
    assert record["raw_shape"] == (1, 3, 6, 6)
    assert record["post_grad_lost_shape"] == (1, 3, 5, 5)
    assert record["post_ownership_shape"] == (1, 3, 5, 5)
    assert record["raw_nonzero"] == 108
    assert record["destination_overlaps_previous"] is False
    torch.testing.assert_close(scnn.saliency_diagnostic_maps["production"], scnn.saliency_map)
    assert scnn.saliency_diagnostic_write_count_maps["raw"].eq(1).all()
    assert scnn.saliency_diagnostic_write_count_maps["grad_lost"][..., :5, :5].eq(1).all()
    assert scnn.saliency_diagnostic_write_count_maps["grad_lost"][..., 5, :].eq(0).all()
    assert scnn.saliency_diagnostic_write_count_maps["ownership"][..., :5, :5].eq(1).all()


@pytest.mark.cpu_safe
def test_capture_snapshots_location_and_clears_probe_on_failure():
    """Mutable tile coordinates cannot redirect a write or survive failure."""
    scnn = _diagnostic_buffers(4, 6)
    layer = SimpleNamespace(seen_indices=Box(0, 0, 0, 0, None))
    location = Box(1, 2, 2, 2, Sides(False, False, False, False))
    with capture_input_gradient(scnn.capture, torch.ones(1, 3, 2, 2), location, layer) as tile:
        location.y = 0
        location.x = 0
        tile.sum().backward()
    expected = torch.zeros_like(scnn.saliency_map)
    expected[..., 1:3, 2:4] = 1
    torch.testing.assert_close(scnn.saliency_map, expected, rtol=0, atol=0)
    assert scnn.saliency_diagnostic_records[0]["input_loc"] == {"y": 1, "x": 2}
    assert scnn.capture.probe is None
    with pytest.raises(RuntimeError, match="injected failure"):
        with capture_input_gradient(scnn.capture, torch.ones(1, 3, 2, 2), location, layer):
            raise RuntimeError("injected failure")
    assert scnn.capture.probe is None
    torch.testing.assert_close(scnn.saliency_map, expected, rtol=0, atol=0)
