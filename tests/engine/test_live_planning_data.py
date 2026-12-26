"""Data-only checks for live tile planning; no model probes are required."""
from types import SimpleNamespace

import pytest

from lightstream.core.engine.image_tile_plan import ImageTilePlan
from lightstream.core.engine.planning import (
    compute_full_output_sizes,
    compute_multi_output_input_step,
    compute_valid_input_step,
    compute_valid_output_sizes,
)
from lightstream.core.geometry import Sides, tile_grid


pytestmark = pytest.mark.cpu_safe


def test_odd_rectangle_edge_snap_and_single_tile():
    rows, cols = tile_grid(25, 31, 12, 14, 8, 10)
    plan = ImageTilePlan(25, 31, 12, 14, 8, 10, rows, cols, (2, 2))
    tiles = list(plan)
    assert [(y, x) for y, x, _ in tiles] == [
        (0, 0), (0, 10), (0, 18),
        (8, 0), (8, 10), (8, 18),
        (14, 0), (14, 10), (14, 18),
    ]
    assert tiles[-1][2] == Sides(False, False, True, True)
    assert all(any(y <= yy < y + 12 and x <= xx < x + 14
                   for y, x, _ in tiles)
               for yy in range(25) for xx in range(31))
    assert list(ImageTilePlan(9, 11, 12, 14, 8, 10, 1, 1, (2, 2))) == [
        (0, 0, Sides(True, True, True, True))
    ]


def test_joint_periods_round_to_lcm():
    geometry = SimpleNamespace(tile_output_shapes=[(1, 1, 20, 20)] * 2,
                               output_stride_per_output=[(1, 2, 3), (1, 3, 2)])
    step = compute_multi_output_input_step(
        geometry, [10, 8], [8, 10], lambda: (18, 18), lambda: (4, 4)
    )
    assert step == (12, 12)


def test_strided_encoder_upsampling_decoder_sizes_and_alignment():
    loss = SimpleNamespace(top=1, bottom=1, left=2, right=2)
    conv = dict(kernel_size=(3, 3), dilation=(1, 1), padding=(1, 1), stride=(2, 2))
    geometry = SimpleNamespace(
        tile_output_shapes=[(1, 1, 12, 14)], tile_output_lost_all=[loss],
        output_stride_per_output=[(1, 1, 1)],
        output_size_transforms_per_output=[[conv, {"scale_factor": (2, 2)}]],
    )
    assert compute_valid_output_sizes(geometry) == ([10], [10])
    assert compute_full_output_sizes(geometry, (1, 1, 12, 14),
                                     SimpleNamespace(shape=(1, 1, 25, 31))) == ([26], [32])
    assert compute_valid_input_step(geometry, [10], [10], None,
                                    lambda: (9, 9), lambda: (2, 2)) == (8, 8)


def test_output_size_fallback_uses_input_tile_shape():
    geometry = SimpleNamespace(
        tile_output_shapes=[(1, 1, 6, 7)],
        output_stride_per_output=[(1, 2, 2)],
        output_size_transforms_per_output=None,
    )
    image = SimpleNamespace(shape=(1, 1, 25, 31))
    assert compute_full_output_sizes(geometry, (1, 1, 12, 14), image) == ([12], [15])
