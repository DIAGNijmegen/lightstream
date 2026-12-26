"""Delayed replay controls and independent CUDA FP64 gradient comparisons."""

import copy

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.engine.state import ForwardState
from lightstream.core.engine.tiled_backward import map_gradients
from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.reducers import MeanReducer
from tests.helpers.equivalence import Result, assert_equivalent, run_pair


@pytest.mark.cpu_safe
def test_internal_slots_preserve_hidden_reducer_inputs():
    """Only public gradients enter replay; a positional payload has no leaf."""
    dense = torch.empty(1, 2, 4, 6)
    pooled = torch.empty(1, 5, 1, 1)
    grad = {"z": [pooled], "a": dense}
    _, spec = _flatten_output_structure(grad)
    slots = map_gradients(grad, spec, [0, 2], {0: dense.shape, 2: pooled.shape}, {2}, 4)
    assert slots[0] is dense and slots[2] is pooled
    assert slots[1] is slots[3] is None


@pytest.mark.cpu_safe
@pytest.mark.parametrize("invalid", ["container", "count", "channels", "extent", "pooled"])
def test_invalid_public_gradient_metadata(invalid):
    """Reject the entire gradient tree before a single tile can run."""
    dense = torch.empty(1, 2, 4, 6)
    pooled = torch.empty(1, 5, 1, 1)
    grad = (dense, pooled)
    _, spec = _flatten_output_structure(grad)
    indices = [0, 2]
    if invalid == "container":
        grad = list(grad)
    elif invalid == "count":
        indices = [0]
    elif invalid == "channels":
        grad = dense[:, :1], pooled
    elif invalid == "extent":
        grad = dense.transpose(-2, -1), pooled
    else:
        grad = dense, pooled.expand(-1, -1, 2, 1)
    with pytest.raises(ValueError, match="structure|count|gradient"):
        map_gradients(grad, spec, indices, {0: dense.shape, 2: pooled.shape}, {2}, 3)


@pytest.mark.cpu_safe
def test_cleanup_attempts_every_reset_even_when_reporting_fails():
    """A broken exception formatter cannot bury the error from autograd."""
    events = []

    class CleanupError(Exception):
        def __repr__(self):
            raise RuntimeError("formatter failure")

    def broken():
        events.append("failed")
        raise CleanupError()

    state = ForwardState(phase="backward")
    state.cleanup.callback(events.append, "done")
    state.cleanup.callback(broken)
    state.cleanup.callback(events.append, "first")
    state.close(RuntimeError("original"))
    assert events == ["first", "failed", "done"] and state.phase == "idle"


@pytest.fixture
def gpu():
    """Refuse CPU execution before constructing any reference or streamed layer."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for replay parity")
    torch.manual_seed(337)
    return {"device": torch.device("cuda"), "dtype": torch.float64}


class Residual(nn.Module):
    """Share the input between a three-pixel stencil and a pointwise skip."""

    def __init__(self):
        super().__init__()
        self.stencil = nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, image):
        return image + self.stencil(image)


class Pyramid(nn.Module):
    """Feed a resampled head and a terminal mean from a shared strided trunk."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.resize = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.pool = MeanReducer(accumulator_dtype=torch.float64)

    def forward(self, image, mask=None):
        coarse = self.encoder(image)
        full = self.resize(coarse)
        return {"coarse": coarse, "full": full, "mean": self.pool(full, mask=mask)}


def snapshot(model, image, output):
    """Collect all named gradients, retaining absence for T02 preflight."""
    return Result(output, image.grad, {name: p.grad for name, p in model.named_parameters()})


def assert_parity(reference, actual, tile_shape):
    """Allow FP64 reduction reordering while preserving strict spatial checks."""
    for result in (reference, actual):
        assert result.input_gradient is not None
        assert all(g is not None for g in result.parameter_gradients.values())
    assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=tile_shape)


@pytest.mark.cuda
@pytest.mark.parametrize("height,width,tile", [(9, 13, 8), (17, 21, 12), (25, 27, 8)])
def test_residual_halo_contributions_match_native(gpu, height, width, tile):
    """Several independently owned queries can contribute to one input pixel."""
    model = Residual().to(**gpu).eval()
    image = torch.randn(1, 3, height, width, **gpu)
    tile_shape = (1, 3, tile, tile)
    expected, actual = run_pair(model, image, torch.randn_like(image), tile_shape=tile_shape)
    assert_parity(expected, actual, tile_shape)


@pytest.mark.cuda
@pytest.mark.parametrize("pooled", [False, True])
def test_shifted_stride_two_last_query_and_reducer(gpu, pooled):
    """The last 2 by 3 payload on a 5 by 7 crop begins at output (2, 3)."""
    conv = nn.Conv2d(3, 2, kernel_size=2, stride=2, bias=False, **gpu)
    with torch.no_grad():
        conv.weight.fill_(1)
    model = nn.Sequential(conv, MeanReducer(accumulator_dtype=torch.float64)) if pooled else conv
    model = model.to(**gpu).eval()
    image = torch.randn(1, 3, 9, 13, **gpu)
    upstream = image.new_zeros((1, 2, 1, 1) if pooled else (1, 2, 4, 6))
    upstream[0, 0, -1, -1] = 1
    # The independent T02 constructor accepts rectangular tile shapes.
    tile_shape = (1, 3, 6, 8)
    expected, actual = run_pair(model, image, upstream, tile_shape=tile_shape)
    assert_parity(expected, actual, tile_shape)
    stencil = torch.zeros_like(image)
    if pooled:
        stencil[..., :8, :12] = 1 / 24
    else:
        stencil[..., 6:8, 10:12] = 1
    torch.testing.assert_close(actual.input_gradient, stencil, rtol=1e-9, atol=1e-11)


def prepare(model, size):
    """Install a square analytical plan without input scaling or transfer."""
    return prepare_streaming(model, tile_size=size, copy_to_gpu=False,
                             normalize_on_gpu=False, verbose=False)


@pytest.mark.cuda
@pytest.mark.parametrize("size,height,width", [(12, 14, 16), (16, 26, 34), (12, 30, 38)])
def test_mixed_stride_delayed_replay_uses_recorded_grid(gpu, size, height, width, monkeypatch):
    """Use a native uninstalled oracle and disallow replanning after forward."""
    reference = Pyramid().to(**gpu).eval()
    engine = prepare(copy.deepcopy(reference), size)
    image = torch.randn(1, 3, height, width, **gpu, requires_grad=True)
    tiled = image.detach().clone().requires_grad_()
    mask = torch.zeros(height, width, device="cuda", dtype=torch.bool)
    mask[1:-1, 2:-1] = True
    expected = reference(image, mask=mask)
    with torch.no_grad():
        actual = engine(tiled, mask=mask)
    pending = engine._forward_state
    recorded = tuple(pending.tiles)
    assert len(recorded) > 1
    replayed = []
    replay_tile = engine._run_backward_tile

    def observe_tile(context, y, x, sides):
        replayed.append((y, x, sides))
        replay_tile(context, y, x, sides)

    def unexpected_plan(*args, **kwargs):
        pytest.fail("delayed replay must use the recorded traversal")

    monkeypatch.setattr(engine, "_plan_image", unexpected_plan)
    monkeypatch.setattr(engine, "_run_backward_tile", observe_tile)
    gradients = {key: torch.randn_like(value) for key, value in expected.items()}
    torch.autograd.backward(tuple(expected.values()), tuple(gradients.values()))
    engine.backward(tiled, gradients)
    assert tuple(replayed) == recorded and pending.replay_index == len(recorded)
    assert pending.phase == "idle" and not pending.reducer_states
    assert_parity(snapshot(reference, image, expected), snapshot(engine.stream_module, tiled, actual),
                  (1, 3, size, size))


@pytest.mark.cuda
def test_standalone_spatial_replay_remains_supported(gpu):
    """The unrecorded single-head route can accumulate without a stitched output."""
    reference = nn.Sequential(nn.Conv2d(3, 2, 1, **gpu)).eval()
    engine = prepare(copy.deepcopy(reference), 8)
    image = torch.randn(1, 3, 11, 13, requires_grad=True, **gpu)
    tiled = image.detach().clone().requires_grad_()
    expected = reference(image)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    engine.backward(tiled, upstream)
    assert engine._forward_state.phase == "idle"
    assert_parity(snapshot(reference, image, None), snapshot(engine.stream_module, tiled, None),
                  (1, 3, 8, 8))


@pytest.mark.cuda
@pytest.mark.parametrize("problem", ["tree", "spatial", "reducer"])
def test_failed_preflight_cannot_consume_reducer_or_add_gradients(gpu, problem, monkeypatch):
    """Validate all leaves before any adapter starts or parameter receives a gradient."""
    engine = prepare(Pyramid().to(**gpu).eval(), 12)
    image = torch.randn(1, 3, 18, 22, **gpu)
    output = engine(image)
    grad = {name: torch.ones_like(value) for name, value in output.items()}
    if problem == "tree":
        grad = tuple(grad.values())
    elif problem == "spatial":
        grad["full"] = grad["full"][..., :-1]
    else:
        grad["mean"] = grad["mean"].expand(-1, -1, 2, 1)
    pending = engine._forward_state
    adapter, = pending.reducer_states
    monkeypatch.setattr(adapter, "start_backward_replay", lambda: pytest.fail("premature start"))
    with pytest.raises(ValueError, match="structure|gradient"):
        engine.backward(image, grad)
    assert all(p.grad is None for p in engine.parameters())
    assert pending.phase == "idle" and not pending.reducer_states and not pending.tiles
    assert pending.image is None and adapter._last_inputs is adapter._last_output is None


class SpatialPair(nn.Module):
    """Two public grids for the historical planless multi-head route."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Conv2d(3, 2, 1)
        self.coarse = nn.Conv2d(3, 4, 2, stride=2)

    def forward(self, image):
        return self.dense(image), self.coarse(image)


@pytest.mark.cuda
def test_standalone_mixed_grid_matches_native(gpu):
    """Spatial-only branches share origins and sum into the same image leaf."""
    reference = SpatialPair().to(**gpu).eval()
    engine = prepare(copy.deepcopy(reference), 8)
    image = torch.randn(1, 3, 14, 18, requires_grad=True, **gpu)
    tiled = image.detach().clone().requires_grad_()
    outputs = reference(image)
    gradients = tuple(torch.randn_like(head) for head in outputs)
    torch.autograd.backward(outputs, gradients)
    engine.backward(tiled, gradients)
    assert engine._forward_state.phase == "idle"
    assert_parity(snapshot(reference, image, None), snapshot(engine.stream_module, tiled, None),
                  (1, 3, 8, 8))


@pytest.mark.cuda
def test_replay_failure_resets_layers_and_preserves_original_error(gpu, monkeypatch):
    """Fail after one committed tile, unwind every cursor and discard statistics."""
    engine = prepare(Pyramid().to(**gpu).eval(), 12)
    image = torch.randn(1, 3, 18, 22, **gpu)
    output = engine(image)
    grad = {name: torch.ones_like(value) for name, value in output.items()}
    pending = engine._forward_state
    adapter, = pending.reducer_states
    starts = []
    resets = []
    layer = engine.stream_module.encoder
    reset = layer.reset
    original = engine._run_backward_tile
    start = adapter.start_backward_replay
    failed = False

    def track_start():
        starts.append(True)
        start()

    def track_reset():
        reset()
        resets.append(pending.replay_index)
        if failed:
            raise ValueError("secondary layer cleanup")

    def fail_after_one(*args):
        nonlocal failed
        if pending.replay_index == 2:
            failed = True
            raise RuntimeError("original second tile failure")
        original(*args)
        assert pending.replay_index not in resets

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "start_backward_replay", track_start)
        patch.setattr(layer, "reset", track_reset)
        patch.setattr(engine, "_run_backward_tile", fail_after_one)
        with pytest.raises(RuntimeError, match="original second tile failure"):
            engine.backward(image, grad)
    assert starts == [True] and resets[-1] == 2
    assert layer.input_loc.sides is None
    assert pending.phase == "idle" and not pending.tiles and not pending.reducer_states
    assert pending.image is pending.active_source_image is None
    assert adapter._last_inputs is adapter._last_output is None
    assert adapter.state.statistics is adapter.state.statistic_gradients is None
    with pytest.raises(RuntimeError, match="requires prior streaming forward"):
        engine.backward(image, grad)

    # Tile 0 contributed before the failure. Start a clean optimization step.
    engine.zero_grad(set_to_none=True)
    engine(image)
    engine.backward(image, grad)
    assert engine._forward_state.phase == "idle"
    assert layer.input_loc.sides is None
    assert layer.weight.grad is not None
    with pytest.raises(RuntimeError, match="requires prior streaming forward"):
        engine.backward(image, grad)
