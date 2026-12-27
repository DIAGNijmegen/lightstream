"""Data-only checks for live tile planning; no model probes are required."""
from types import SimpleNamespace

import pytest

from lightstream.core.engine.planning import ImageTilePlan
from lightstream.core.engine.planning import compute_valid_output_sizes
from lightstream.core.analytical_geometry.alignment import replay_alignment
from lightstream.core.analytical_geometry.rules import Spatial
from lightstream.core.geometry import Lost
from lightstream.core.scnn.scnn import StreamingCNN
from torch import nn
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
    """Distinct dense branches share an input origin on the common physical grid."""
    geometry = SimpleNamespace(
        output_grids=(
            Spatial(10, 8, 1, (2, 3), (0, 0), Lost(0, 0, 0, 0)),
            Spatial(8, 10, 1, (3, 2), (0, 0), Lost(0, 0, 0, 0)),
        ),
        output_paths=("first", "second"), required_input_alignment=(4, 4), reducer_groups=(),
    )
    alignment, step = replay_alignment(geometry, (Lost(0, 0, 0, 0),) * 2)
    assert alignment == step == (12, 12)


def test_strided_encoder_upsampling_decoder_sizes_and_alignment():
    loss = SimpleNamespace(top=1, bottom=1, left=2, right=2)
    grid = SimpleNamespace(tile_output_shapes=[(1, 1, 12, 14)], tile_output_lost_all=[loss])
    assert compute_valid_output_sizes(grid) == ([10], [10])

    model = nn.Sequential(
        nn.Conv2d(1, 1, 3, stride=2, padding=1),
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
    )
    engine = StreamingCNN(model, (1, 1, 12, 14))
    image = SimpleNamespace(shape=(1, 1, 25, 31))
    assert engine._compute_full_output_sizes(image) == ([26], [32])
    assert engine._compute_internal_alignment() == (2, 2)
    assert engine._compute_valid_input_step([10], [10]) == (8, 10)


def test_output_sizes_use_the_actual_stride_provider():
    """A two-pixel unpadded pool floors each odd axis independently."""
    model = nn.Sequential(nn.AvgPool2d(2))
    engine = StreamingCNN(model, (1, 1, 12, 14))
    image = SimpleNamespace(shape=(1, 1, 25, 31))
    assert engine._compute_full_output_sizes(image) == ([12], [15])
    plan, heights, widths = engine._plan_image(image)
    assert (heights, widths) == ([12], [15])
    assert (plan.image_height, plan.image_width) == (25, 31)
