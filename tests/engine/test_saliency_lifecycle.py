"""Saliency placement metadata and strict CUDA parity through explicit replay."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.engine import saliency
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.reducers import MeanReducer
from tests.helpers.equivalence import Result, assert_equivalent


@pytest.mark.cpu_safe
@pytest.mark.parametrize(
    "y,x,height,width,bounds",
    [
        (0, 0, 8, 8, (0, 0, 8, 8)),
        (3, 5, 8, 8, (3, 5, 11, 13)),
        (4, 6, 5, 7, (4, 6, 9, 13)),
        (4, 6, 1, 1, (4, 6, 5, 7)),
    ],
)
def test_input_window_uses_actual_height_width_in_pixels(y, x, height, width, bounds):
    """Use only the cropped input extent and origin, even for a short final cell."""
    partial = SimpleNamespace(shape=(1, 3, height, width))
    window = saliency._window(y, x, partial)
    assert saliency._bounds(window) == bounds
    assert window[0] is Ellipsis


@pytest.mark.cpu_safe
def test_observer_toggle_restores_hook_mode_and_keeps_user_observers(monkeypatch):
    """Exercise handle ownership on a simple protocol stub without tensor execution."""
    events = []

    class Observer:
        in_channels = 3
        _is_full_backward_hook = None

        def __init__(self):
            self._backward_hooks = {}

        def register_full_backward_hook(self, callback):
            self._is_full_backward_hook = True
            self._backward_hooks["capture"] = callback
            events.append("installed")

            def remove():
                self._backward_hooks.pop("capture")
                events.append("removed")

            return SimpleNamespace(remove=remove)

    class Owner:
        gather_input_gradient = True

    layer = Observer()
    engine = Owner()
    engine.stream_module = SimpleNamespace(modules=lambda: (layer,))
    unrelated = object()
    engine._hooks = [unrelated]
    monkeypatch.setattr(saliency, "StreamingConv2d", Observer)
    for _ in range(3):
        for _ in range(2):
            saliency.register_input_saliency_hook(engine)
            assert len(engine._hooks) == 2 and len(layer._backward_hooks) == 1
        engine.gather_input_gradient = False
        saliency.register_input_saliency_hook(engine)
        assert engine._hooks == [unrelated] and engine.saliency_input_module is None
        assert layer._is_full_backward_hook is None and not layer._backward_hooks
        engine.gather_input_gradient = True
    assert events == ["installed", "removed"] * 6

    # Fail after the simulated registration changed the hook-kind marker.
    install = layer.register_full_backward_hook

    def inject_error(callback):
        install(callback)
        raise RuntimeError("interrupted registration")

    monkeypatch.setattr(layer, "register_full_backward_hook", inject_error)
    with pytest.raises(RuntimeError, match="interrupted registration"):
        saliency.register_input_saliency_hook(engine)
    assert layer._is_full_backward_hook is None and not layer._backward_hooks
    assert engine._hooks == [unrelated] and engine.saliency_input_module is None


@pytest.fixture
def gpu():
    """Fail before constructing a network if FP64 CUDA placement is unavailable."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for saliency replay checks")
    torch.manual_seed(341)
    return {"device": torch.device("cuda"), "dtype": torch.float64}


def prepare(model, size, *, enabled=True, diagnostics=True):
    """Install the public analytical engine with unscaled model input."""
    engine = prepare_streaming(
        model, tile_size=size, saliency=enabled, diagnose_saliency_assembly=diagnostics,
        copy_to_gpu=False, normalize_on_gpu=False, verbose=False,
    )
    assert engine.device.type == "cuda" and engine.dtype == torch.float64
    return engine


def gradient_result(model, output, gradient):
    """Snapshot the native or tiled gradients under the same parameter paths."""
    return Result(output, gradient, {name: p.grad for name, p in model.named_parameters()})


def compare_capture(engine, native, image, *, requires_grad, diagnostics):
    """Compare support, NCHW values, the caller's gradient and named parameters."""
    reference_input = image.detach().clone().requires_grad_()
    expected = native(reference_input)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    source = image.detach().clone().requires_grad_(requires_grad)
    if requires_grad:
        source.grad = torch.full_like(source, 0.125)
    before = source.detach().clone()
    with torch.no_grad():
        actual = engine(source)
    origins = tuple((int(y), int(x)) for y, x, _ in engine._forward_state.tiles)
    engine.backward(source, upstream.clone())
    assert engine._forward_state.phase == "idle"
    torch.testing.assert_close(source, before, rtol=0, atol=0)
    assert source.requires_grad is requires_grad
    if requires_grad:
        torch.testing.assert_close(source.grad, reference_input.grad + 0.125, rtol=1e-9, atol=1e-11)
    else:
        assert source.grad is None

    assembled = engine.saliency_map
    assert assembled.device.type == "cpu" and assembled.dtype == torch.float64
    assert tuple(assembled.shape) == tuple(image.shape) and not assembled.requires_grad
    reference = reference_input.grad.cpu()
    limit = 1e-11 + 1e-9 * reference.abs()
    missing = (reference.abs() > limit) & (assembled.abs() <= limit)
    extra = (reference.abs() <= limit) & (assembled.abs() > limit)
    assert not missing.any() and not extra.any()
    left = gradient_result(native, expected, reference_input.grad)
    right = gradient_result(engine.stream_module, actual, assembled.to(image.device))
    assert all(value is not None for value in left.parameter_gradients.values())
    # FP64 tile summation changes reduction order. Keep the T02 thresholds.
    assert_equivalent(left, right, rtol=1e-9, atol=1e-11, tile_shape=engine.tile_shape)

    assert hasattr(engine, "saliency_diagnostic_maps") is diagnostics
    assert hasattr(engine, "saliency_coverage_map") is diagnostics
    if diagnostics:
        assert engine.saliency_coverage_map.all()
        assert engine.saliency_diagnostic_count_maps is engine.saliency_diagnostic_write_count_maps
        for key in ("raw", "production"):
            torch.testing.assert_close(engine.saliency_diagnostic_maps[key], assembled, rtol=0, atol=0)
        records = engine.saliency_diagnostic_records
        assert [(r["input_loc"]["y"], r["input_loc"]["x"]) for r in records] == list(origins)
    return origins


@pytest.mark.cuda
@pytest.mark.parametrize(
    "size,height,width,requires_grad,diagnostics",
    [(8, 11, 13, True, True), (12, 13, 15, False, False), (8, 17, 21, False, True)],
)
def test_shifted_softplus_stack_matches_native(gpu, size, height, width, requires_grad, diagnostics):
    """Preserve the convolution–Softplus–convolution contract on a shifted rectangle."""
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1, **gpu),
        nn.Softplus(),
        nn.Conv2d(4, 2, 3, padding=1, **gpu),
    ).eval()
    native = copy.deepcopy(model)
    # This established direct engine route accepts Softplus independently of
    # the operator registry used by public analytical preparation.
    engine = StreamingEngine(
        model, tile_shape=(1, 3, size, size), saliency=True, deterministic=True,
        diagnose_saliency_assembly=diagnostics, copy_to_gpu=False, normalize_on_gpu=False,
        statistics_on_cpu=False,
    )
    assert engine.device.type == "cuda" and engine.dtype == torch.float64
    image = torch.randn((1, 3, height, width), **gpu)
    origins = compare_capture(engine, native, image, requires_grad=requires_grad, diagnostics=diagnostics)
    assert origins[-1] == (height - size, width - size)
    if (height, width) == (11, 13):
        assert origins[-1] == (3, 5)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "size,height,width", [(8, 9, 13), (12, 20, 26), (8, 19, 27)],
)
def test_strided_first_layer_uses_image_origins(gpu, size, height, width):
    """An odd input has a partial final stride cell in both axes."""
    model = nn.Sequential(nn.Conv2d(3, 2, 3, stride=2, padding=1, **gpu)).eval()
    native = copy.deepcopy(model)
    engine = prepare(model, size)
    image = torch.randn((1, 3, height, width), **gpu)
    origins = compare_capture(engine, native, image, requires_grad=True, diagnostics=True)
    y, x = origins[-1]
    assert (y, x) == (2 * ((height - size + 1) // 2), 2 * ((width - size + 1) // 2))
    edge = engine.saliency_diagnostic_records[-1]
    assert edge["stride"][-2:] == (2, 2)
    assert edge["candidate_destination_slices"]["raw"] == (y, x, height, width)


@pytest.mark.cuda
def test_cancelled_overlap_and_written_zero_have_separate_evidence(gpu):
    """Queries six and seven straddle a seam and cancel at input column six."""
    model = nn.Sequential(nn.Conv2d(3, 1, 3, padding=1, bias=False, **gpu)).eval()
    with torch.no_grad():
        model[0].weight.fill_(1)
    engine = prepare(model, 8)
    image = torch.randn(1, 3, 11, 13, **gpu)
    output = engine(image)
    upstream = torch.zeros_like(output)
    upstream[..., 3, 6] = 1
    upstream[..., 3, 7] = -1
    engine.backward(image, upstream)
    expected = torch.zeros_like(engine.saliency_map)
    expected[..., 2:5, 5] = 1
    expected[..., 2:5, 8] = -1
    torch.testing.assert_close(engine.saliency_map, expected, rtol=0, atol=0)
    assert engine.saliency_coverage_map.all()
    assert engine.saliency_nonzero_coverage_map[..., 3, 6].all()
    assert not engine.saliency_nonzero_coverage_map[..., 0, 0].any()
    assert engine.saliency_diagnostic_write_count_maps["raw"][..., 3, 6].eq(2).all()
    assert engine.saliency_diagnostic_write_count_maps["raw"][..., 0, 0].eq(0).all()


class SkipRGB(nn.Module):
    """The direct input branch bypasses the observed convolution entirely."""

    def __init__(self, **options):
        super().__init__()
        self.filter = nn.Conv2d(3, 3, 3, padding=1, **options)

    def forward(self, image):
        return image + self.filter(image)


@pytest.mark.cuda
def test_capture_includes_both_input_paths(gpu):
    """A module-local gradient alone misses the identity branch."""
    model = SkipRGB(**gpu).eval()
    native = copy.deepcopy(model)
    engine = prepare(model, 8)
    image = torch.randn(1, 3, 13, 15, **gpu)
    compare_capture(engine, native, image, requires_grad=True, diagnostics=True)


@pytest.mark.cuda
def test_non_rgb_input_preserves_leaf_gradient_without_an_observer(gpu):
    """A one-channel image reaches the generic input capture route."""
    model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1, **gpu)).eval()
    native = copy.deepcopy(model)
    engine = StreamingEngine(
        model, tile_shape=(1, 1, 8, 8), saliency=True, deterministic=True,
        diagnose_saliency_assembly=True, copy_to_gpu=False, normalize_on_gpu=False,
        statistics_on_cpu=False,
    )
    assert engine.device.type == "cuda" and engine.saliency_input_module is None
    image = torch.randn(1, 1, 11, 13, **gpu)
    compare_capture(engine, native, image, requires_grad=True, diagnostics=True)


@pytest.mark.cuda
@pytest.mark.parametrize("enabled,diagnostics", [(False, False), (False, True), (True, False), (True, True)])
def test_diagnostics_follow_current_slide_and_disable_enable(gpu, enabled, diagnostics):
    """Match the two user options across activation and restoration cycles."""
    original = nn.Conv2d(3, 2, 1, **gpu)
    model = nn.Sequential(original).eval()
    engine = prepare(model, 8, enabled=enabled, diagnostics=diagnostics)
    image = torch.randn(1, 3, 9, 13, **gpu)
    previous = None
    for _ in range(3):
        layer = engine.stream_module[0]
        assert len(layer._backward_hooks) == len(engine._hooks) == int(enabled)
        assert tuple(name for name, _ in engine.named_parameters()) == (
            "stream_module.0.weight", "stream_module.0.bias",
        )
        output = engine(image)
        engine.backward(image, torch.ones_like(output))
        assert hasattr(engine, "saliency_map") is enabled
        assert hasattr(engine, "saliency_diagnostic_maps") is (enabled and diagnostics)
        if enabled:
            assert engine.saliency_map is not previous
            previous = engine.saliency_map
        engine.disable()
        assert engine.stream_module[0] is original
        assert engine.saliency_input_module is None and not engine._hooks
        assert not layer._backward_hooks and not original._backward_hooks
        assert original._is_full_backward_hook is None
        engine.enable()
    engine.disable()


@pytest.mark.cuda
def test_failure_drops_partial_maps_and_retry_uses_only_current_slide(gpu):
    """The input map and all alternatives must belong to one completed traversal."""
    model = nn.Sequential(nn.Conv2d(3, 2, 3, padding=1, **gpu)).eval()
    native = copy.deepcopy(model)
    engine = prepare(model, 8)
    image = torch.randn(1, 3, 11, 13, **gpu)
    output = engine(image)
    pending = engine._forward_state
    capture = engine._input_saliency
    layer = engine.saliency_input_module

    def reject_second(module, inputs, output):
        if pending.phase == "backward" and pending.replay_index == 2:
            raise RuntimeError("injected partial saliency failure")

    with layer.register_forward_hook(reject_second):
        with pytest.raises(RuntimeError, match="partial saliency failure"):
            engine.backward(image, torch.ones_like(output))
    assert pending.phase == "idle" and capture.probe is None
    assert len(capture.diagnostics.records) == 1
    assert not hasattr(engine, "_input_saliency") and not hasattr(engine, "saliency_map")
    assert not hasattr(engine, "saliency_diagnostic_records")
    assert len(engine._hooks) == len(layer._backward_hooks) == 1
    engine.zero_grad(set_to_none=True)
    compare_capture(engine, native, image, requires_grad=False, diagnostics=True)
    engine.diagnose_saliency_assembly = False
    engine.zero_grad(set_to_none=True)
    native.zero_grad(set_to_none=True)
    compare_capture(engine, native, image, requires_grad=False, diagnostics=False)
    assert not hasattr(engine, "saliency_diagnostic_write_count_maps")
    engine.gather_input_gradient = False
    engine._register_input_saliency_hook()
    assert not engine._hooks and not layer._backward_hooks
    with torch.inference_mode():
        engine(image)
    assert not hasattr(engine, "saliency_map")
    engine.disable()


class MaskedMean(nn.Module):
    """Expose the full spatial selection to the independent reducer oracle."""

    def __init__(self, **options):
        super().__init__()
        self.encoder = nn.Conv2d(3, 2, 3, padding=1, **options)
        self.pool = MeanReducer(accumulator_dtype=torch.float64)

    def forward(self, image, mask=None):
        return self.pool(self.encoder(image), mask=mask)


@pytest.mark.cuda
def test_empty_domain_distinguishes_valid_zero_from_no_replay(gpu):
    """Excluded queries write true zeros while a discarded pass has no map."""
    model = MaskedMean(**gpu).eval()
    native = copy.deepcopy(model)
    engine = prepare(model, 8)
    image = torch.randn(1, 3, 11, 13, requires_grad=True, **gpu)
    tiled = image.detach().clone().requires_grad_()
    mask = torch.zeros(11, 13, device="cuda", dtype=torch.bool)
    engine(tiled, mask=mask)
    engine.release_slide_state()
    assert not hasattr(engine, "saliency_map")
    expected = native(image, mask=mask)
    actual = engine(tiled, mask=mask)
    upstream = torch.ones_like(expected)
    expected.backward(upstream)
    engine.backward(tiled, upstream)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(tiled.grad, image.grad, rtol=0, atol=0)
    torch.testing.assert_close(engine.saliency_map, image.grad.cpu(), rtol=0, atol=0)
    assert engine.saliency_coverage_map.all()
    assert not engine.saliency_nonzero_coverage_map.any()
    assert not engine.saliency_diagnostic_write_count_maps["raw"].any()
    for (name, p), (key, q) in zip(native.named_parameters(), engine.stream_module.named_parameters()):
        assert name == key and p.grad is not None and q.grad is not None
        torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=0)
