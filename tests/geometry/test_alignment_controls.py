"""Hand-derived alignment controls, without model execution."""

from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.alignment import minimum_rectangular_tile, replay_alignment
from lightstream.core.analytical_geometry.rules import Spatial
from lightstream.core.geometry import Lost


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
    from lightstream.core.registry import OperatorRegistration

    class StrideRule:
        version = 1

        def forward(self, context):
            grid = context.resolve(context.args[0]).grid
            return ForwardGeometry(replace(grid, height=grid.height // 2, width=grid.width // 3,
                                           stride=(2, 3)), (2, 3), (2, 3))

        def backward(self, context, forward, output_lost):
            return BackwardGeometry((OperandDependency("image", Lost(0, 0, 0, 0)),))

        def output_size(self, sizes, metadata):
            return tuple(value // scale for value, scale in zip(sizes[0], metadata))

    rule = StrideRule()
    registration = OperatorRegistration("method", "stride", rule)
    calls = (ForwardCall("out", "stride", (Operand("image"),), (), ("image",),
                         None, registration),)
    geometry = build_forward_plan(calls, "image", (8, 12), 1, ("out",), ("output",),
                                  ("tensor",), ((0,),))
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
