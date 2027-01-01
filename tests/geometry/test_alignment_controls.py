"""Hand-derived alignment controls, without model execution."""

from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.alignment import replay_alignment
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def minimum_rectangular_tile(evaluate, upper, period):
    """Exhaustive test oracle for a componentwise minimum within a finite bound.

    ``evaluate`` returns False only for a tile too small for replay. Structural
    and provider errors must propagate to the caller.
    Enumerating candidates avoids assuming monotonicity of custom size rules.
    An incomparable set of valid minima is rejected rather than misreported
    as a unique rectangle. The caller supplies a known valid upper bound.
    """
    for name, pair in (("upper", upper), ("period", period)):
        if len(pair) != 2 or any(type(x) is not int or x <= 0 for x in pair):
            raise ValueError(f"{name} must be a positive height-width pair")
    minimum = None
    for height in range(1, upper[0] + 1):
        for width in range(1, upper[1] + 1):
            if evaluate((height, width)):
                if minimum is None:
                    minimum = (height, width)
                    if width == 1:
                        return minimum
                elif width < minimum[1]:
                    raise ValueError("valid tile sizes have incompatible rectangular minima")
                break
    if minimum is None:
        raise ValueError(f"no valid tile within {upper} and period {period}")
    return minimum


def test_rectangular_grouped_heads_and_shifted_step():
    first = Spatial(8, 10, 4, (2, 3), (0, 0), Lost(1, 1, 1, 1))
    second = Spatial(8, 10, 4, (2, 3), (0, 0), Lost(2, 1, 1, 2))
    geometry = SimpleNamespace(output_grids=(first, second), output_paths=("mask[0]", "mask[1]"),
                               reducer_groups=((0, 1),), required_input_alignment=(4, 3))
    period, step = replay_alignment(geometry, (first.lost, second.lost))
    assert period == (4, 3)
    assert step == (8, 21)
    # Any shifted final origin snapped to the period retains both grid phases.
    assert all(value % align == 0 for value, align in zip(step, period))


def test_head_bounds_intersect_forward_validity_on_each_side():
    grid = Spatial(12, 15, 1, (2, 3), (0, 0), Lost(2, 1, 1, 3))
    geometry = SimpleNamespace(output_grids=(grid,), output_paths=("image",),
                               reducer_groups=(), required_input_alignment=(4, 6))

    # Wider bounds cannot extend ownership beyond the forward-valid interior.
    assert replay_alignment(geometry, (Lost(0, 0, 0, 0),)) == ((4, 6), (16, 30))
    # Each side independently uses the stricter of the two bounds.
    assert replay_alignment(geometry, (Lost(0, 3, 4, 0),)) == ((4, 6), (12, 24))
    # A stricter bound can eliminate every positive aligned step.
    with pytest.raises(ValueError, match="no positive aligned replay step"):
        replay_alignment(geometry, (Lost(10, 0, 0, 0),))


def test_no_replay_step_and_conflicting_group_phase():
    first = Spatial(3, 5, 1, (2, 2), (0, 0), Lost(1, 1, 1, 1))
    second = Spatial(3, 5, 1, (2, 2), (1, 0), Lost(1, 1, 1, 1))
    geometry = SimpleNamespace(output_grids=(first, second), output_paths=("a", "b"),
                               reducer_groups=((0, 1),), required_input_alignment=(4, 2))
    with pytest.raises(ValueError, match="phases"):
        replay_alignment(geometry, (first.lost, second.lost))
    geometry.output_grids = (first, first)
    with pytest.raises(ValueError, match="no positive aligned replay step"):
        replay_alignment(geometry, (first.lost, first.lost))


def test_rectangular_minimum_and_incomparable_candidates():
    def evaluate(size):
        return size[0] >= 8 and size[1] >= 12
    assert minimum_rectangular_tile(evaluate, (12, 18), (4, 3)) == (8, 12)

    def incomparable(size):
        return size[0] >= 8 or size[1] >= 12
    with pytest.raises(ValueError, match="incompatible rectangular minima"):
        minimum_rectangular_tile(incomparable, (8, 12), (4, 3))

def test_finalize_static_strided_plan_preserves_size_and_dependencies():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.alignment import finalize_plan
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.operators.base import (
        BackwardGeometry, ForwardGeometry, Operand, OperandDependency,
    )
    from lightstream.core.analytical_geometry.operators.sizing import TileRule
    from lightstream.core.analytical_geometry.requirements import derive_requirements
    from lightstream.core.registry import OperatorRegistration

    class StrideRule:
        version = 1

        def tile_rule(self, call):
            return TileRule.window(1, stride=(2, 3))

        def forward(self, context):
            grid = context.resolve(context.args[0]).grid
            return ForwardGeometry(replace(grid, height=(grid.height + 1) // 2,
                                           width=(grid.width + 2) // 3,
                                           stride=(2, 3)), (2, 3), (2, 3))

        def backward(self, context, forward, output_lost):
            return BackwardGeometry((OperandDependency("image", Lost(0, 0, 0, 0)),))

        def output_size(self, sizes, metadata):
            return tuple((value + scale - 1) // scale for value, scale in zip(sizes[0], metadata))

    rule = StrideRule()
    registration = OperatorRegistration("method", "stride", rule)
    calls = (ForwardCall("out", "stride", (Operand("image"),), (), ("image",),
                         None, registration),)
    geometry = build_forward_plan(calls, "image", (8, 12), 1, ("out",), ("output",),
                                  ("tensor",), ((0,),))

    requirements = derive_requirements(calls, "image", ("out",), ("output",), ((0,),))
    assert requirements.minimum_tile_size == (2, 3)
    finished, input_bounds = finalize_plan(bind_forward_plan(geometry, calls), calls, (2, 3))
    assert finished.output_size_transforms == geometry.output_size_transforms
    assert finished.minimum_tile_size == (2, 3)
    assert finished.required_input_alignment == (2, 3)
    assert finished.safe_step == (8, 12)
    metadata = dict(finished.calls[0].metadata)
    assert metadata["dependency_loss"] == (0, 0, 0, 0)
    assert metadata["operand_dependencies"] == (("image", (0, 0, 0, 0)),)
    assert input_bounds == ("image", (0, 0, 0, 0))
    assert all(offset % period == 0 for offset, period in zip(finished.safe_step, (2, 3)))


def test_bounded_real_convolution_finds_minimum_and_rejects_small_tile():
    from lightstream.core.analytical_geometry.alignment import build_bounded_plan
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.operators.base import Operand
    from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
    from lightstream.core.registry import OperatorRegistration

    config = SimpleNamespace(kernel_size=(3, 5), stride=(1, 1), padding=(1, 2),
                             dilation=(1, 1), padding_mode="zeros", out_channels=1)
    rule = ConvolutionGeometry()
    registration = OperatorRegistration("module", "conv", rule)
    calls = (ForwardCall("out", "conv", (Operand("image"),), (), ("image",),
                         config, registration),)

    candidates = []

    def factory(size):
        candidates.append(size)
        geometry = build_forward_plan(calls, "image", size, 1, ("out",), ("output",),
                                      ("tensor",), ((0,),))
        return bind_forward_plan(geometry, calls), calls

    plan = build_bounded_plan(factory, (8, 12), (8, 12))
    assert candidates == [(8, 12)]
    assert plan.minimum_tile_size == (3, 5)
    # A padded interior window must cover three rows and five columns.
    def has_window(size):
        return size[0] >= 3 and size[1] >= 5

    assert minimum_rectangular_tile(has_window, (8, 12), (1, 1)) == plan.minimum_tile_size
    assert plan.safe_step == (6, 8)
    assert plan.input_dependency == ("image", (0, 0, 0, 0))
    origin = tuple(3 * step for step in plan.safe_step)
    assert all(value % period == 0 for value, period in zip(origin, plan.required_input_alignment))
    with pytest.raises(InvalidTileError):
        build_bounded_plan(factory, (2, 5), (8, 12))
    assert candidates == [(8, 12), (2, 5)]
    with pytest.raises(ValueError, match="supplied minimum"):
        build_bounded_plan(factory, (8, 12), (8, 12), minimum_tile_size=(4, 5))
    with pytest.raises(ValueError, match="positive height-width pair"):
        build_bounded_plan(factory, (8, 12), (8, 12), minimum_tile_size=(True, 5))


def test_odd_strided_tile_search_and_real_shifted_origin():
    from lightstream.core.analytical_geometry.alignment import build_bounded_plan
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.operators.base import Operand
    from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
    from lightstream.core.engine.planning import ImageTilePlan
    from lightstream.core.geometry import tile_grid
    from lightstream.core.registry import OperatorRegistration

    config = SimpleNamespace(kernel_size=(1, 1), stride=(2, 2), padding=(0, 0),
                             dilation=(1, 1), padding_mode="zeros", out_channels=1)
    registration = OperatorRegistration("module", "conv", ConvolutionGeometry())
    calls = (ForwardCall("out", "conv", (Operand("image"),), (), ("image",),
                         config, registration),)
    candidates = []

    def factory(size):
        candidates.append(size)
        geometry = build_forward_plan(calls, "image", size, 1, ("out",), ("output",),
                                      ("tensor",), ((0,),))
        return bind_forward_plan(geometry, calls), calls

    plan = build_bounded_plan(factory, (9, 11), (9, 11))
    assert plan.minimum_tile_size == (2, 2)
    assert plan.safe_step == (10, 12)
    assert plan.required_input_alignment == (2, 2)
    assert candidates == [(9, 11)]
    rows, cols = tile_grid(24, 30, 9, 11, *plan.safe_step)
    traversal = list(ImageTilePlan(24, 30, 9, 11, *plan.safe_step, rows, cols,
                                   plan.required_input_alignment))
    assert [(y, x) for y, x, _ in traversal][-1] == (16, 20)
    assert all(y % 2 == 0 and x % 2 == 0 for y, x, _ in traversal)
    assert traversal[-1][2].bottom and traversal[-1][2].right
    from lightstream.core.analytical_geometry.alignment import finalize_plan
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    with pytest.raises(InvalidTileError, match=r"input tile \(1, 1\).*period \(2, 2\)"):
        bound, small_calls = factory((1, 1))
        finalize_plan(bound, small_calls, (2, 2))
    bound, small_calls = factory((2, 2))
    small_plan, _ = finalize_plan(bound, small_calls, (2, 2))
    small_rows, small_cols = tile_grid(4, 4, 2, 2, *small_plan.safe_step)
    small_tiles = list(ImageTilePlan(4, 4, 2, 2, *small_plan.safe_step,
                                     small_rows, small_cols, small_plan.required_input_alignment))
    assert (small_tiles[-1][0], small_tiles[-1][1]) == (2, 2)


def test_search_propagates_provider_value_errors():
    def evaluate(size):
        if size == (2, 1):
            raise ValueError("unsupported configuration")
        return size == (1, 2)

    with pytest.raises(ValueError, match="unsupported configuration"):
        minimum_rectangular_tile(evaluate, (3, 3), (2, 2))


def test_resampled_group_allows_origin_difference_but_not_stride_difference():
    first = Spatial(4, 4, 1, (2, 2), (0, 0), Lost(0, 0, 0, 0))
    second = Spatial(4, 4, 1, (2, 2), (1, 0), Lost(0, 0, 0, 0), resampled=True)
    geometry = SimpleNamespace(output_grids=(first, second), output_paths=("a", "b"),
                               reducer_groups=((0, 1),), required_input_alignment=(2, 2))
    assert replay_alignment(geometry, (first.lost, second.lost)) == ((2, 2), (8, 8))
    from dataclasses import replace
    for grids in ((first, replace(second, phase=(2, 0))),
                  (replace(second, phase=(2, 0)), first)):
        geometry.output_grids = grids
        with pytest.raises(ValueError, match="phases"):
            replay_alignment(geometry, (first.lost, second.lost))
    geometry.output_grids = (first, replace(second, stride=(1, 2)))
    with pytest.raises(ValueError, match="stride"):
        replay_alignment(geometry, (first.lost, second.lost))


def test_resampling_requires_aligned_physical_extents_and_bounded_request():
    from lightstream.core.analytical_geometry.alignment import build_bounded_plan
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.operators.base import Operand
    from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
    from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
    from lightstream.core.analytical_geometry.operators.structural import MergeGeometry
    from lightstream.core.registry import OperatorRegistration

    conv = SimpleNamespace(kernel_size=(1, 1), stride=(2, 2), padding=(0, 0),
                           dilation=(1, 1), padding_mode="zeros", out_channels=1)
    def rule(name, provider):
        return OperatorRegistration("method", name, provider)
    calls = (
        ForwardCall("down", "conv", (Operand("image"),), (), ("image",), conv,
                    rule("conv", ConvolutionGeometry())),
        ForwardCall("up", "up", (Operand("down"),), (), ("down",), ("nearest", 2, None),
                    rule("up", InterpolationGeometry())),
        ForwardCall("out", "add", (Operand("image"), Operand("up")), (), ("image", "up"), None,
                    rule("add", MergeGeometry("add"))),
    )
    candidates = []

    def factory(size):
        candidates.append(size)
        geometry = build_forward_plan(calls, "image", size, 1, ("out",), ("output",),
                                      ("tensor",), ((0,),))
        return bind_forward_plan(geometry, calls), calls

    plan = build_bounded_plan(factory, (10, 12), (10, 12))
    assert candidates == [(10, 12)]
    assert plan.minimum_tile_size == (2, 2)

    def complete_cells(size):
        return size[0] % 2 == 0 and size[1] % 2 == 0

    assert minimum_rectangular_tile(complete_cells, (10, 12), (2, 2)) == plan.minimum_tile_size
    with pytest.raises(InvalidTileError):
        build_bounded_plan(factory, (9, 11), (10, 12))
    assert candidates == [(10, 12), (9, 11)]
    with pytest.raises(ValueError, match="exceeds search upper bound"):
        build_bounded_plan(factory, (11, 12), (10, 12))
    with pytest.raises(InvalidTileError):
        factory((1, 1))


def test_opposite_group_losses_limit_both_axes_and_round_to_period():
    first = Spatial(10, 10, 1, (1, 1), (0, 0), Lost(3, 3, 0, 0))
    second = Spatial(10, 10, 1, (1, 1), (0, 0), Lost(0, 0, 3, 3))
    common = Lost(3, 3, 3, 3)
    geometry = SimpleNamespace(output_grids=(first, second), output_paths=("a", "b"),
                               reducer_groups=((0, 1),), required_input_alignment=(1, 1))
    assert replay_alignment(geometry, (common, common)) == ((1, 1), (4, 4))
    geometry.required_input_alignment = (3, 3)
    assert replay_alignment(geometry, (common, common)) == ((3, 3), (3, 3))
    geometry.required_input_alignment = (5, 5)
    with pytest.raises(ValueError, match="no positive aligned replay step"):
        replay_alignment(geometry, (common, common))
    from dataclasses import replace
    geometry.output_grids = (replace(first, stride=(2, 2)), replace(second, stride=(2, 2)))
    geometry.required_input_alignment = (3, 3)
    assert replay_alignment(geometry, (common, common)) == ((6, 6), (6, 6))
    with pytest.raises(ValueError, match="no positive aligned replay step"):
        replay_alignment(geometry, (Lost(5, 5, 5, 5),) * 2)
    geometry.output_grids = (first, second)
    # Independent outputs retain their own seven-position interiors.
    geometry.reducer_groups = ((0,), (1,))
    geometry.required_input_alignment = (1, 1)
    assert replay_alignment(geometry, (first.lost, second.lost)) == ((1, 1), (7, 7))
