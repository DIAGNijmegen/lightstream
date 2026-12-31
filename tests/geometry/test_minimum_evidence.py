"""Compare exact requirements to small concrete grids using operator metadata only."""

from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.alignment import finalize_plan
from lightstream.core.analytical_geometry.errors import InvalidTileError
from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.operators.spatial.pooling import PoolingGeometry
from lightstream.core.analytical_geometry.operators.structural import MergeGeometry
from lightstream.core.analytical_geometry.requirements import derive_requirements
from lightstream.core.geometry import Lost
from lightstream.core.registry import OperatorRegistration


pytestmark = pytest.mark.cpu_safe


def _call(name, provider, configuration, *inputs):
    registration = OperatorRegistration("module", name, provider)
    return ForwardCall(name, name, tuple(map(Operand, inputs)), (), inputs, configuration, registration)


def _conv(name, source, kernel=3, stride=1, padding=1):
    settings = SimpleNamespace(kernel_size=kernel, stride=stride, padding=padding,
                               padding_mode="zeros", dilation=1, out_channels=3)
    return _call(name, ConvolutionGeometry(), settings, source)


def _prove(calls, minimum, tile, step, *, heads=None, groups=None):
    """Enumerate tiny rectangles only in this test, using concrete operator math.

    One axis at a time crosses its hand-derived threshold. The other axis
    stays at the minimum. The oracle bypasses the symbolic requirements check
    and performs a concrete dependency walk for each queried rectangle.
    """
    heads = heads or (calls[-1].call_id,)
    paths = tuple(f"output.{head}" for head in heads)
    groups = groups or tuple((index,) for index in range(len(heads)))
    requirements = derive_requirements(calls, "image", heads, paths, groups)
    assert requirements.minimum_tile_size == minimum

    def concrete(size):
        geometry = build_forward_plan(calls, "image", size, 3, heads, paths, ("tensor",), groups)
        finished, _ = finalize_plan(bind_forward_plan(geometry, calls), calls, minimum)
        return finished

    for axis, lower in enumerate(minimum):
        accepted = []
        for extent in range(1, lower + 4):
            candidate = (extent, minimum[1]) if axis == 0 else (minimum[0], extent)
            try:
                concrete(candidate)
            except InvalidTileError:
                with pytest.raises(InvalidTileError):
                    requirements.check(candidate)
            else:
                requirements.check(candidate)
                accepted.append(extent)
        assert accepted == list(range(lower, lower + 4, requirements.tile_multiple[axis]))

    result = concrete(tile)
    assert result.safe_step == step
    assert result.required_input_alignment == requirements.required_input_alignment
    return requirements, result


def test_three_convolutions_retain_only_the_center_at_seven():
    # Three unit-radius convolutions discard 1 + 1 + 1 sites per side.
    calls = (_conv("first", "image"), _conv("second", "first"), _conv("third", "second"))
    _, plan = _prove(calls, (7, 7), (8, 13), (2, 7))
    assert plan.output_grids[0].lost == Lost(3, 3, 3, 3)


def test_residual_projection_and_two_windows_need_eight_pixels_for_one_jump():
    # The stride-two main window loses the first coarse cell. The next
    # window needs three complete cells starting at index one. Their centers
    # are 2, 4 and 6, so the final tap is input 7. The shortcut loses none.
    calls = (
        _conv("down", "image", stride=2),
        _conv("main", "down"),
        _conv("shortcut", "image", kernel=1, stride=2, padding=0),
        _call("sum", MergeGeometry("add"), None, "main", "shortcut"),
    )
    requirements, plan = _prove(calls, (8, 8), (18, 20), (12, 14))
    assert requirements.tile_multiple == (1, 1)
    assert requirements.required_input_alignment == (2, 2)
    assert plan.output_grids[0].lost == Lost(2, 2, 1, 1)
    report = requirements.explain(plan)
    assert "height 9 - 2 - 1 = 6 output positions at stride 2" in report
    assert "width 10 - 2 - 1 = 7 output positions at stride 2" in report
    assert "height step limited by output.sum at sum: 12 rounded down to a multiple of 2 gives 12" in report
    assert "width step limited by output.sum at sum: 14 rounded down to a multiple of 2 gives 14" in report
    assert "Input replay border: Lost(top=0, left=0, bottom=6, right=6) input positions" in report


def test_centered_neighborhood_keeps_exactly_one_query_at_the_minimum():
    # A query needs one row and three columns on each side. The geometry
    # provider only reads this descriptor, with no attention implementation.
    config = SimpleNamespace(kernel_size=(3, 7), dilation=1)
    calls = (_call("queries", NeighborhoodAttentionGeometry(), config, "image"),)
    _, plan = _prove(calls, (3, 7), (9, 15), (7, 9))
    assert plan.output_grids[0].lost == Lost(1, 3, 1, 3)


def test_segmentation_skip_and_half_pixel_decoder_require_two_coarse_cells():
    # Complete pairs shrink by two, then double. Bilinear support drops the
    # first and last query, leaving two positions from four input pixels.
    pool = SimpleNamespace(kernel_size=2, stride=2, padding=0, ceil_mode=False)
    calls = (
        _call("encode", PoolingGeometry("average"), pool, "image"),
        _call("decode", InterpolationGeometry(), ("bilinear", 2, False), "encode"),
        _call("mask", MergeGeometry("add"), None, "image", "decode"),
    )
    requirements, plan = _prove(calls, (4, 4), (10, 12), (8, 10))
    assert requirements.tile_multiple == (2, 2)
    report = requirements.explain(plan)
    assert "preceding aligned height 2" in report
    assert "preceding aligned width 2" in report
    assert "safe_step (8, 10)" in report
    assert "crop (top, left, bottom, right) (1, 1, 1, 1)" in report


def test_different_heads_determine_height_and_width_bounds():
    # A vertical five-tap window loses two rows at each end. Its horizontal
    # sibling loses three columns at each end. Each axis has a unique owner.
    calls = (_conv("tall", "image", (5, 1), padding=(2, 0)),
             _conv("wide", "image", (1, 7), padding=(0, 3)))
    requirements, plan = _prove(calls, (5, 7), (12, 17), (8, 11), heads=("tall", "wide"))
    assert tuple(limit.call_id for limit in requirements.limits) == ("tall", "wide")
    lines = requirements.explain(plan).splitlines()
    assert "output.tall at tall" in lines[0] and "height 4" in lines[0]
    assert "output.wide at wide" in lines[1] and "width 6" in lines[1]
    assert "height step limited by output.tall at tall: 8" in lines[-2]
    assert "width step limited by output.wide at wide: 11" in lines[-1]
    assert "crop (top, left, bottom, right) (2, 0, 2, 0)" in lines[3]
    assert "crop (top, left, bottom, right) (0, 3, 0, 3)" in lines[4]


def test_reducer_reports_the_intersection_of_its_payloads():
    # A pointwise weight map shares the support of the feature it weights.
    calls = (_conv("feature", "image", (3, 5), padding=(1, 2)),
             _conv("weight", "image", 1, padding=0))
    requirements, plan = _prove(calls, (3, 5), (8, 11), (6, 7),
                                heads=("feature", "weight"), groups=((0, 1),))
    assert plan.output_grids[1].lost == Lost(0, 0, 0, 0)
    report = requirements.explain(plan)
    assert "payloads (0, 1) share interior crop (1, 2, 1, 2)" in report
    assert "height step limited by output.feature at feature, output.weight at weight: 6" in report
    assert "width step limited by output.feature at feature, output.weight at weight: 7" in report


def test_grouped_asymmetric_resampling_square_has_concrete_plan():
    calls = (_conv("down", "image", kernel=1, stride=(2, 3), padding=0),
             _call("up", InterpolationGeometry(), ("nearest", (2, 3), None), "down"),
             _conv("wide", "up", (1, 7), padding=(0, 3)),
             _conv("high", "up", (5, 1), padding=(2, 0)))
    heads, paths, groups = ("wide", "high"), ("wide", "high"), ((0, 1),)
    requirements = derive_requirements(calls, "image", heads, paths, groups)
    assert requirements.minimum_tile_size == (6, 9)
    assert requirements.tile_multiple == (2, 3)
    assert requirements.minimum_square_tile_size == 12
    geometry = build_forward_plan(calls, "image", (12, 12), 3, heads, paths,
                                  ("tensor",), groups)
    plan, _ = finalize_plan(bind_forward_plan(geometry, calls), calls,
                            requirements.minimum_tile_size)
    assert all(step > 0 for step in plan.safe_step)
    assert plan.reducer_groups == groups


def test_equal_head_bounds_are_order_independent():
    """Two equal head constraints keep the same minimum and both limit replay."""
    calls = (_conv("first", "image", 3, padding=1),
             _conv("second", "image", 3, padding=1))
    for heads in (("first", "second"), ("second", "first")):
        requirements, plan = _prove(calls, (3, 3), (9, 9), (7, 7), heads=heads)
        assert requirements.minimum_square_tile_size == 3
        report = requirements.explain(plan)
        assert "output.first at first" in report
        assert "output.second at second" in report
        assert "safe_step (7, 7)" in report
