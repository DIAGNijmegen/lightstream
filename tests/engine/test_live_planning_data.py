"""Data-only checks for live tile planning; no model probes are required."""
from types import SimpleNamespace

import pytest

from lightstream.core.engine.planning import ImageInspection, ImageTilePlan, bind_image, compute_valid_output_sizes
from lightstream.core.analytical_geometry.alignment import replay_alignment
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost
from lightstream.core.engine.streaming_engine import StreamingEngine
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


def test_bind_image_preserves_head_order_and_snaps_each_axis():
    """Bind image metadata once and keep the same row-major starts for replay."""
    tile_shape = (1, 3, 12, 16)
    step = (6, 12)
    alignment = (2, 4)
    image = SimpleNamespace(shape=(1, 3, 21, 41))
    plan, heights, widths = bind_image(
        image, tile_shape, ([21, 11], [41, 11]), step, alignment
    )
    assert (heights, widths) == ([21, 11], [41, 11])
    assert (plan.valid_input_height, plan.valid_input_width) == step
    assert (plan.n_rows, plan.n_cols) == (3, 4)

    # The final origin must reach (9, 25) and align to the next (2, 4) lattice point.
    tiles = list(plan)
    assert [(y, x) for y, x, _ in tiles] == [
        (0, 0), (0, 12), (0, 24), (0, 28),
        (6, 0), (6, 12), (6, 24), (6, 28),
        (10, 0), (10, 12), (10, 24), (10, 28),
    ]
    assert tiles[-1][2] == Sides(False, False, True, True)
    assert list(plan) == tiles

    small = SimpleNamespace(shape=(1, 3, 9, 11))
    single, heights, widths = bind_image(
        small, tile_shape, ([9, 5], [11, 3]), step, alignment
    )
    assert (heights, widths) == ([9, 5], [11, 3])
    assert (single.n_rows, single.n_cols) == (1, 1)
    assert list(single) == [(0, 0, Sides(True, True, True, True))]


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
    engine = StreamingEngine(model, (1, 1, 12, 14))
    image = SimpleNamespace(shape=(1, 1, 25, 31))
    assert engine._compute_full_output_sizes(image) == ([26], [32])
    assert engine.required_input_alignment == (2, 2)
    assert engine.inspect_image((1, 1, 25, 31)).step == (8, 10)


def test_output_sizes_use_the_actual_stride_provider():
    """A two-pixel unpadded pool floors each odd axis independently."""
    model = nn.Sequential(nn.AvgPool2d(2))
    engine = StreamingEngine(model, (1, 1, 12, 14))
    image = SimpleNamespace(shape=(1, 1, 25, 31))
    assert engine._compute_full_output_sizes(image) == ([12], [15])
    plan, heights, widths = engine._plan_image(image)
    assert (heights, widths) == ([12], [15])
    assert (plan.image_height, plan.image_width) == (25, 31)


def test_inspection_reports_shifted_origins_and_windows_without_live_state():
    """Inspect an odd image without retaining it or changing replay state."""
    engine = StreamingEngine(nn.Identity(), (1, 1, 12, 14))
    inspection = engine.inspect_image((1, 1, 25, 31))
    tiles = tuple(inspection.plan)
    assert inspection.step == (12, 14)
    assert [(y, x) for y, x, _ in tiles] == [
        (0, 0), (0, 14), (0, 17),
        (12, 0), (12, 14), (12, 17),
        (13, 0), (13, 14), (13, 17),
    ]
    assert inspection.windows(*tiles[-1]) == ((13, 17, 25, 31),)
    assert inspection.output_sizes == ((25, 31),)
    assert engine.replay_origins == ()
    assert engine._forward_state.image is None


def test_inspection_windows_follow_actual_tile_origin_not_nominal_edge_snap():
    """Head windows use runtime floor-divided starts even at a shifted edge."""
    plan = ImageTilePlan(11, 11, 6, 6, 4, 4, 3, 3, (1, 1))
    view = ImageInspection(
        plan=plan, output_sizes=((6, 6), (11, 11)), strides=((2, 2), (1, 1)),
        losses=((0, 0, 0, 0), (1, 1, 1, 1)),
        tile_output_sizes=(((6, 6), ((3, 3), (6, 6))),),
    )
    y, x, sides = tuple(plan)[-1]
    assert (y, x) == (5, 5)
    assert view.windows(y, x, sides) == ((2, 2, 5, 5), (6, 6, 11, 11))
    assert ImageTilePlan.head_output_window(y, x, (2, 2), (3, 3), sides, (6, 6)) == (3, 3)

    # Alignment can snap the final start past the last full-tile position.
    # These two internal heads also represent a two-payload reducer group.
    # The common width is 8 - 2 - 2 = 4, exactly one alignment period.
    short_plan = ImageTilePlan(13, 13, 8, 8, 4, 4, 3, 3, (4, 4))
    short_view = ImageInspection(
        plan=short_plan, output_sizes=((13, 13), (13, 13)),
        strides=((1, 1), (1, 1)), losses=((1, 1, 1, 1), (2, 2, 2, 2)),
        tile_output_sizes=(
            ((8, 8), ((8, 8), (8, 8))),
            ((5, 5), ((5, 5), (5, 5))),
        ),
    )
    first, *_, last = tuple(short_plan)
    assert first[:2] == (0, 0) and last[:2] == (8, 8)
    assert short_view.windows(*first) == ((0, 0, 7, 7), (0, 0, 6, 6))
    assert short_view.windows(*last) == ((9, 9, 13, 13), (10, 10, 13, 13))


def test_tile_start_logging_only_traverses_at_debug(caplog):
    """Disabled diagnostics never consume the replay iterable."""
    import logging

    from lightstream.core.engine import planning

    class CountingTiles:
        def __init__(self):
            self.traversals = 0

        def __iter__(self):
            self.traversals += 1
            yield 2, 3, None
            yield 5, 7, None

    tiles = CountingTiles()
    with caplog.at_level(logging.INFO, logger=planning.logger.name):
        planning._log_forward_tile_starts(tiles)
        planning._log_backward_tile_starts(tiles)
    assert tiles.traversals == 0
    with caplog.at_level(logging.DEBUG, logger=planning.logger.name):
        planning._log_forward_tile_starts(tiles)
        planning._log_backward_tile_starts(tiles)
    assert tiles.traversals == 2
    assert [record.getMessage() for record in caplog.records] == [
        "forward tile starts: [(2, 3), (5, 7)]",
        "backward tile starts: [(2, 3), (5, 7)]",
    ]
