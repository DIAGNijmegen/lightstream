"""Data-only checks of output ownership and reducer mask assembly on CPU."""

from types import SimpleNamespace

import pytest
import torch

from lightstream.core.engine.assembly import ModelOutputsMixin, claim_output_region
from lightstream.core.engine.tiled_forward_state import TiledForwardState
from lightstream.core.geometry import Box, Sides


pytestmark = pytest.mark.cpu_safe


def test_shifted_rectangles_and_small_image_have_one_owner():
    for height, width, boxes in [
        (5, 7, [(0, 3, 0, 4), (0, 3, 3, 7), (2, 5, 0, 4), (2, 5, 3, 7)]),
        (2, 3, [(0, 2, 0, 3)]),
    ]:
        counts = torch.zeros((height, width), dtype=torch.int64)
        seen = set()
        claimed = []
        for y0, y1, x0, x1 in boxes:
            actual = claim_output_region((y0, y1, x0, x1), None, claimed, (height, width), torch.device('cpu'))
            for y in range(y0, y1):
                for x in range(x0, x1):
                    assert actual[y - y0, x - x0].item() == ((y, x) not in seen)
                    seen.add((y, x))
            counts[y0:y1, x0:x1] += actual.to(dtype=torch.int64)
        assert torch.equal(counts, torch.ones_like(counts))


def test_mask_grids_are_independent_and_equivalent_heads_share():
    assembly = ModelOutputsMixin()
    assembly._forward_state = TiledForwardState()
    assembly.device = torch.device('cpu')
    state = assembly._forward_state
    state.active_reducer_mask_image = torch.empty((1, 1, 3, 4))
    state.active_reducer_mask = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    reducer = SimpleNamespace(mask_resize=True, mask_resize_mode='nearest')
    state.reducer_head_map = {0: reducer, 1: reducer, 2: reducer}
    state.output_heights = [2, 2, 4]
    state.output_widths = [3, 3, 2]
    first = assembly._get_prepared_reducer_domain_mask(0)
    assert first is assembly._get_prepared_reducer_domain_mask(1)
    second = assembly._get_prepared_reducer_domain_mask(2)
    for actual, height, width in [(first, 2, 3), (second, 4, 2)]:
        expected = torch.tensor([[bool(state.active_reducer_mask[y * 3 // height, x * 4 // width])
                                  for x in range(width)] for y in range(height)])
        assert torch.equal(actual, expected)
    assert first is not second


def test_invalid_mask_and_slice_are_rejected():
    image = torch.empty((2, 1, 3, 4))
    with pytest.raises(ValueError, match='must be'):
        ModelOutputsMixin._normalize_reducer_mask(torch.ones((3, 3, 4)), image)
    with pytest.raises(ValueError, match='outside mask bounds'):
        ModelOutputsMixin._slice_reducer_mask(torch.ones((3, 4), dtype=torch.bool), 0, 4, 0, 4,
                                              context='test', expected_shape=(4, 4))


def test_mixed_dense_and_reducer_heads_are_dispatched():
    class Recorder:
        def __init__(self):
            self.tiles = []

        def accumulate_stream_tile(self, **kwargs):
            self.tiles.append(kwargs)

    assembly = ModelOutputsMixin()
    assembly._forward_state = TiledForwardState()
    assembly.device = torch.device('cpu')
    reducer = Recorder()
    assembly._forward_state.reducer_head_map = {1: reducer}
    assembly._forward_state.reducer_input_indices = {1: (1,)}
    assembly._forward_state.output_heights = [2, 2]
    assembly._forward_state.output_widths = [3, 3]
    dense = torch.arange(6).reshape(1, 1, 2, 3)
    pooled_input = dense + 10
    outputs = [torch.empty_like(dense), None]
    assembly._build_stitched_tile_output = lambda **kwargs: (None, Box(0, -1, 0, -1, kwargs['sides']), kwargs['head_output'])
    sides = Sides(True, True, True, True)
    assembly._stitch_forward_outputs(outputs, [dense, pooled_input], 0, 0, sides, None)
    assert torch.equal(outputs[0], dense)
    assert len(reducer.tiles) == 1
    assert torch.equal(reducer.tiles[0]['trimmed_output'], pooled_input)
    assert reducer.tiles[0]['dst_box'] == (0, 2, 0, 3)
    assert reducer.tiles[0]['user_mask'] is None


def test_dense_shifted_edge_keeps_first_owner():
    assembly = ModelOutputsMixin()
    assembly._forward_state = TiledForwardState()
    outputs = [torch.full((1, 1, 5, 7), -1)]
    sides = Sides(False, False, False, False)
    for value, y, x in [(1, 0, 0), (2, 0, 3), (3, 2, 0), (4, 2, 3)]:
        tile = torch.full((1, 1, 3, 4), value)
        assembly._stitch_non_reducer_output(outputs, 0, tile, Box(y, -1, x, -1, sides))
    expected = torch.tensor([
        [1, 1, 1, 1, 2, 2, 2],
        [1, 1, 1, 1, 2, 2, 2],
        [1, 1, 1, 1, 2, 2, 2],
        [3, 3, 3, 3, 4, 4, 4],
        [3, 3, 3, 3, 4, 4, 4],
    ])
    assert torch.equal(outputs[0][0, 0], expected)


def test_release_clears_dense_ownership():
    from lightstream.core.engine.tiled_forward import TiledForwardMixin

    owner = TiledForwardMixin()
    owner._forward_state = TiledForwardState()
    owner._forward_state.dense_claimed_boxes[0] = Box(0, 3, 4, 0, None)
    owner.release_slide_state()
    assert owner._forward_state.dense_claimed_boxes == {}


def test_dense_single_tile_clips_to_small_output():
    assembly = ModelOutputsMixin()
    assembly._forward_state = TiledForwardState()
    outputs = [torch.full((1, 1, 2, 3), -1)]
    tile = torch.arange(20).reshape(1, 1, 4, 5)
    assembly._stitch_non_reducer_output(outputs, 0, tile, Box(0, -1, 0, -1, None))
    assert torch.equal(outputs[0], tile[..., :2, :3])


def test_replay_shifted_asymmetric_edge_owns_last_gradient_once():
    from lightstream.core.engine.tiled_backward import TiledBackwardMixin
    from lightstream.core.geometry import Lost

    class AssemblyReplay(ModelOutputsMixin, TiledBackwardMixin):
        pass

    engine = AssemblyReplay()
    engine._forward_state = TiledForwardState()
    engine.geometry = SimpleNamespace(
        tile_output_shapes=[(1, 1, 3, 4)],
        output_stride_per_output=[(1, 2, 2)],
        tile_output_lost_all=[Lost(0, 0, 0, 0)],
    )
    engine.device = torch.device('cpu')
    engine.tile_shape = (1, 1, 6, 8)
    engine._backward_head_seen_indices = [Box(0, 0, 0, 0, None)]
    gradient = torch.arange(24).reshape(1, 1, 4, 6)
    context = SimpleNamespace(output_heights=[4], output_widths=[6], image=torch.empty((1, 1, 9, 13)))
    owned = []
    for y, x, height, width, sides in [
        (0, 0, 3, 4, Sides(True, True, False, False)),
        (0, 6, 3, 3, Sides(False, True, True, False)),
        (4, 0, 2, 4, Sides(True, False, False, True)),
        (4, 6, 2, 3, Sides(False, False, True, True)),
    ]:
        tile = torch.empty((1, 1, height, width))
        _, tile_gradient = engine._build_head_backward_pair(
            0, tile, [tile], gradient, y, x, sides, context,
        )
        owned.extend(tile_gradient.flatten().tolist())
    assert sorted(owned) == list(range(24))
    assert owned.count(gradient[0, 0, 3, 5].item()) == 1
    assert engine._build_head_output_window(
        0, 4, 6, Sides(False, False, True, True), [4], [6], gradient,
        tile_output_shape=(1, 1, 2, 3),
    )[:2] == (2, 3)
    engine._forward_state.reducer_head_map[0] = object()
    assert engine._build_head_output_window(
        0, 4, 6, Sides(False, False, True, True), [4], [6], gradient,
        tile_output_shape=(1, 1, 2, 3),
    ) == (2, 3, True)
