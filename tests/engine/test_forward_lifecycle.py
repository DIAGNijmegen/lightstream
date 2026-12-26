"""Forward metadata controls and strict CUDA image/pass/tile integration."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.engine.image_tile_plan import ImageTilePlan
from lightstream.core.engine.lifecycle import LifecycleBindings
from lightstream.core.engine.state import ForwardState, tensor_version, validate_image_shape
from lightstream.core.engine.tiled_forward import bind_reducers
from lightstream.core.reducers import MeanReducer


@pytest.mark.cpu_safe
@pytest.mark.parametrize("shape", [(3, 9, 13), (1, 3, 9, 13, 1), (1, 3, 9, 0), (1, 2, 9, 13)])
def test_invalid_shape_precedes_preparation(shape):
    """Reject missing, extra or empty dimensions and a changed RGB channel count."""
    with pytest.raises(ValueError):
        validate_image_shape(shape, 3)


@pytest.mark.cpu_safe
def test_pending_state_retains_recorded_order_after_a_rejected_replay():
    """Compute shifted origins independently of the size and placement helpers."""
    plan = ImageTilePlan(9, 13, 8, 8, 6, 6, 2, 2, (1, 1))
    state = ForwardState(phase="forward")
    state.open_image(LifecycleBindings([]), plan)
    for index, (y, x, sides) in enumerate(plan):
        state.tiles.append((y, x, sides))
    assert [(y, x) for y, x, _ in state.tiles] == [(0, 0), (0, 5), (1, 0), (1, 5)]
    state.source_shape = (1, 3, 9, 13)
    state.active_source_image = SimpleNamespace(shape=(1, 3, 13, 9))
    state.phase = "pending"
    with pytest.raises(ValueError, match="shape"):
        state.validate_replay_shape((1, 3, 13, 9))
    with pytest.raises(RuntimeError, match="backward"):
        state.check_available()
    assert state.plan is plan and len(state.tiles) == 4
    first = state.tile_context(0, *state.tiles[0])
    last = state.tile_context(3, *state.tiles[-1])
    assert first.input_box.x == 0 and not first.input_box.sides.right
    assert last.input_box.x == 5 and last.input_box.sides.bottom
    state.close()
    assert state.plan is state.active_source_image is None and not state.tiles


@pytest.mark.cpu_safe
def test_reducer_cleanup_is_independent_of_head_discovery():
    """An adapter may have received a tile before a model exception."""
    events = []

    class Adapter:
        def new_run_state(self):
            return SimpleNamespace(statistics=object())

        def bind_run_state(self, payload):
            self.payload = payload

        def release_slide_state(self):
            self.payload.statistics = None
            events.append("released")

    reducer = Adapter()
    state = ForwardState(phase="forward")
    bind_reducers(state, [reducer])
    reducer._last_inputs = (object(),)
    reducer._last_output = reducer._last_inputs[0]
    assert not state.reducer_head_map
    state.close()
    assert events == ["released"] and reducer.payload.statistics is None
    assert reducer._last_inputs is reducer._last_output is None
    assert not state.reducer_states


@pytest.mark.cpu_safe
def test_nested_start_cannot_replace_the_active_owner():
    """Even matching image and options cannot replace a pass in progress."""
    image = SimpleNamespace(_version=5, is_inference=lambda: False)
    state = ForwardState(phase="forward", repeat_key=(False,))
    state.active_source_image = image
    state.active_source_image_version = tensor_version(image)
    assert not state.can_replace(image, None, (False,))
    state.phase = "pending"
    assert state.can_replace(image, None, (False,))
    assert not state.can_replace(image, None, (True,))
    assert not state.can_replace(image, object(), (False,))
    image._version += 1
    assert not state.can_replace(image, None, (False,))


class ObservedHeads(nn.Module):
    """Keep the original root as an observer around a convolution and a mean."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 3, padding=1)
        self.pool = MeanReducer()
        self.events = []
        self.failure = None

    def forward(self, image, mask=None):
        features = self.conv(image)
        return {"dense": features, "mean": self.pool(features, mask=mask)}

    def begin_image(self, plan):
        self.events.append(("image+", plan))

    def end_image(self, plan):
        self.events.append(("image-", plan))
        if self.failure == "cleanup":
            raise ValueError("secondary cleanup")

    def begin_pass(self, plan, phase):
        self.events.append(("pass+", phase))

    def end_pass(self, plan, phase):
        self.events.append(("pass-", phase))

    def begin_tile(self, context):
        self.events.append(("tile+", context))

    def end_tile(self, context):
        self.events.append(("tile-", context))


@pytest.fixture
def cuda_fixture():
    """Fail before constructing a network if the explicit GPU is unavailable."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for forward lifecycle controls")
    torch.manual_seed(39)
    model = ObservedHeads().to(device="cuda", dtype=torch.float64).eval()
    reference = copy.deepcopy(model)
    engine = prepare_streaming(model, tile_size=8, copy_to_gpu=False,
                               normalize_on_gpu=False, verbose=False)
    assert engine.device.type == "cuda"
    image = torch.randn((1, 3, 9, 13), dtype=torch.float64, device="cuda")
    mask = torch.zeros((9, 13), device="cuda", dtype=torch.bool)
    mask[1:8, 2:10] = True
    return engine, model, reference, image, mask


def assert_pass(events, phase, plan):
    """Check all four starts, shifted origins, paired contexts and pass order."""
    assert events[0] == ("pass+", phase)
    assert events[-1] == ("pass-", phase)
    assert len(events) == 10
    for index, (y, x) in enumerate(((0, 0), (0, 5), (1, 0), (1, 5))):
        begin, end = events[1 + 2 * index:3 + 2 * index]
        assert begin[0] == "tile+" and end[0] == "tile-" and begin[1] is end[1]
        context = begin[1]
        assert context.phase == phase and context.index == index and context.plan is plan
        assert (context.input_box.y, context.input_box.x) == (y, x)


@pytest.mark.cuda
def test_delayed_masked_replay_preserves_plan_hooks_and_payloads(cuda_fixture):
    """A delayed pass uses the same shifted starts and masked output ownership."""
    engine, model, reference, image, mask = cuda_fixture
    expected = reference(image, mask=mask)
    with torch.no_grad():
        actual = engine(image, mask=mask, result_on_cpu=True)
    state = engine._forward_state
    plan = state.plan
    assert state.phase == "pending" and state.active_reducer_mask is mask
    assert state.result_device.type == "cpu"
    assert model.events[0] == ("image+", plan)
    assert_pass(model.events[1:], "forward", plan)
    assert state.reducer_states and model.pool._last_inputs is model.pool._last_output is None
    assert set(actual) == set(expected)
    # Both sides use FP64. Permit accumulation order across four tile sums.
    for name in expected:
        assert actual[name].device.type == "cpu"
        assert actual[name].shape == expected[name].shape
        assert actual[name].dtype == expected[name].dtype == torch.float64
        torch.testing.assert_close(actual[name], expected[name].cpu(), rtol=1e-9, atol=1e-11)

    upstream = {name: torch.randn_like(value) for name, value in expected.items()}
    torch.autograd.backward(tuple(expected.values()), tuple(upstream.values()))
    engine.backward(image, upstream)
    assert_pass(model.events[11:-1], "backward", plan)
    assert model.events[-1] == ("image-", plan)
    assert engine._forward_state.phase == "idle"
    assert not state.reducer_states and state.active_source_image is None
    assert model.pool._last_inputs is model.pool._last_output is None
    torch.testing.assert_close(model.conv.weight.grad, reference.conv.weight.grad, rtol=1e-9, atol=1e-11)


@pytest.mark.cuda
def test_identical_evaluation_repeat_and_explicit_release(cuda_fixture):
    """Replacement requires the same versions, placement and completed read."""
    engine, model, _, image, mask = cuda_fixture
    with torch.no_grad():
        first = engine(image, mask=mask)
        second = engine(image, mask=mask)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        pending = engine._forward_state
        for other, selection, cpu in (
            (image.clone(), mask, False), (image, mask.clone(), False), (image, mask, True),
        ):
            with pytest.raises(RuntimeError, match="release_slide_state"):
                engine(other, mask=selection, result_on_cpu=cpu)
            assert engine._forward_state is pending
        mask.logical_not_()
        with pytest.raises(RuntimeError, match="release_slide_state"):
            engine(image, mask=mask)
    engine.release_slide_state()
    assert [event for event, _ in model.events].count("image-") == 2
    engine(image, mask=mask)
    with pytest.raises(RuntimeError, match="release_slide_state"):
        engine(image, mask=mask)
    engine.release_slide_state()


@pytest.mark.cuda
def test_inference_tile_hook_failure_unwinds_and_releases(cuda_fixture):
    """A hook may reject a tile. Cleanup must retain the primary failure."""
    engine, model, _, image, mask = cuda_fixture
    model.failure = "cleanup"

    def reject(module, args, output):
        raise RuntimeError("injected post-model hook failure")

    with torch.inference_mode():
        with model.register_forward_hook(reject):
            with pytest.raises(RuntimeError, match="injected post-model hook failure"):
                engine(image, mask=mask)
        assert [event for event, _ in model.events] == [
            "image+", "pass+", "tile+", "tile-", "pass-", "image-",
        ]
        model.failure = None
        for _ in range(2):
            model.events.clear()
            engine(image, mask=mask)
            plan = model.events[0][1]
            assert_pass(model.events[1:-1], "forward", plan)
            assert model.events[-1] == ("image-", plan)
            assert engine._forward_state.phase == "idle"
            assert engine._forward_state.image is None and not engine._forward_state.tiles
            assert model.pool._last_inputs is model.pool._last_output is None
