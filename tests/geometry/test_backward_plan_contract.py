"""Metadata-only reverse planning contracts."""

import pytest
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.backward import propagate_backward
from lightstream.core.analytical_geometry.forward import plan_resolved_trace
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry
from lightstream.core.geometry import Lost

pytestmark = pytest.mark.cpu_safe


def test_fork_rejoin_unions_dependencies_and_repeated_operands():
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Conv2d(3, 3, 3, padding=1)
            self.right = nn.Identity()

        def forward(self, image):
            if not isinstance(image, Proxy):
                raise AssertionError("symbolic tracing only")
            left = self.left(image)
            right = self.right(image)
            merged = left + right
            return merged + merged

    trace = trace_calls(Network(), default_registry())
    plan, calls = plan_resolved_trace(trace, (15, 19), 3)
    heads, records, image = propagate_backward(plan, calls)
    assert heads == (Lost(1, 1, 1, 1),)
    assert image == (trace.image, Lost(0, 0, 0, 0))
    assert len(records) == 4
    assert len(records[-1][2]) == 1
    assert records[-1][2][0][0] == records[-2][0]


def test_custom_backward_receives_call_context_and_local_metadata():
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.operators.base import (
        BackwardGeometry, ForwardGeometry, GeometryOperator, Operand, OperandDependency,
    )
    from lightstream.core.registry import OperatorRegistration

    class Custom(GeometryOperator):
        def forward(self, context):
            return ForwardGeometry(context.resolve(context.args[0]).grid, ("local", 3))

        def backward(self, context, forward, output_lost):
            assert context.call_id == "custom"
            assert context.args == (Operand("image"), Operand("image"))
            assert context.kwargs == (("factor", 7),)
            assert context.configuration == ("configuration",)
            assert forward.size_metadata == ("local", 3)
            return BackwardGeometry((OperandDependency("image", output_lost),))

    provider = Custom()
    registration = OperatorRegistration("method", "custom", provider)
    call = ForwardCall("custom", "custom", (Operand("image"), Operand("image")),
                       (("factor", 7),), ("image",), ("configuration",), registration)
    geometry = build_forward_plan((call,), "image", (9, 13), 3,
                                  ("custom", "custom"), ("a", "b"),
                                  ("tensor",), ((0, 1),))
    heads, records, image = propagate_backward(bind_forward_plan(geometry, (call,)), (call,))
    assert heads == (Lost(0, 0, 0, 0), Lost(0, 0, 0, 0))
    assert records[0][2] == (("image", Lost(0, 0, 0, 0)),)
    assert image == ("image", Lost(0, 0, 0, 0))


def test_invalid_backward_operand_reports_call():
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.operators.base import (
        BackwardGeometry, ForwardGeometry, GeometryOperator, Operand, OperandDependency,
    )
    from lightstream.core.registry import OperatorRegistration

    class Invalid(GeometryOperator):
        def forward(self, context):
            return ForwardGeometry(context.resolve(context.args[0]).grid)

        def backward(self, context, forward, output_lost):
            return BackwardGeometry((OperandDependency("unknown", Lost(0, 0, 0, 0)),))

    call = ForwardCall("bad_call", "bad", (Operand("image"),), (), ("image",), None,
                       OperatorRegistration("method", "bad", Invalid()))
    geometry = build_forward_plan((call,), "image", (9, 13), 3, ("bad_call",),
                                  ("output",), ("tensor",), ((0,),))
    with pytest.raises(ValueError, match="bad_call.*unknown"):
        propagate_backward(bind_forward_plan(geometry, (call,)), (call,))


def test_empty_reducer_group_is_rejected_before_backward():
    from lightstream.core.analytical_geometry.forward import build_forward_plan

    with pytest.raises(ValueError, match="groups"):
        build_forward_plan((), "image", (9, 13), 3, ("image",), ("output",),
                           ("tensor",), ((), (0,)))


def test_grouped_payloads_intersect_unequal_borders():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.operators.base import (
        BackwardGeometry, ForwardGeometry, GeometryOperator, Operand, OperandDependency,
    )
    from lightstream.core.registry import OperatorRegistration

    class Borders(GeometryOperator):
        def forward(self, context):
            return ForwardGeometry(replace(context.resolve(context.args[0]).grid,
                                           lost=Lost(*context.configuration)))

        def backward(self, context, forward, output_lost):
            return BackwardGeometry((OperandDependency("image", output_lost),))

    registration = OperatorRegistration("method", "borders", Borders())
    calls = tuple(ForwardCall(name, "borders", (Operand("image"),), (), ("image",),
                              borders, registration) for name, borders in (
        ("a", (1, 2, 3, 1)), ("b", (3, 1, 2, 4))))
    geometry = build_forward_plan(calls, "image", (17, 19), 3, ("a", "b"),
                                  ("pool[0]", "pool[1]"), ("tensor",), ((0, 1),))
    heads, records, image = propagate_backward(bind_forward_plan(geometry, calls), calls)
    common = Lost(3, 2, 3, 4)
    assert heads == (common, common)
    assert tuple(record[2][0][1] for record in records) == (common, common)
    assert image == ("image", common)


def test_bilinear_and_nearest_dependencies_overlap_differently():
    from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
    from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
    from lightstream.core.analytical_geometry.spatial import Spatial

    source = Spatial(8, 10, 3, (2, 2), (0, 0), Lost(0, 0, 0, 0))
    provider = InterpolationGeometry()
    results = []
    for mode, corners in (("bilinear", False), ("nearest", None)):
        context = OperatorContext("upsample", mode, (Operand("x"),), (),
                                  (SpatialOperand("x", source),), (mode, 2, corners))
        forward = provider.forward(context)
        results.append(provider.backward(context, forward, Lost(2, 2, 2, 2)).dependencies[0].lost)
    # Bilinear's half-pixel taps still reach the outer source positions;
    # nearest's retained queries omit one position on each edge.
    assert results == [Lost(0, 0, 0, 0), Lost(1, 1, 1, 1)]


def test_tile_errors_are_distinct_from_structural_errors():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.forward import _valid_grid
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.spatial import Spatial

    grid = Spatial(4, 5, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0), phase=(0, 0))
    with pytest.raises(InvalidTileError, match="tiny"):
        _valid_grid(replace(grid, lost=Lost(2, 0, 2, 0)), "tiny")
    with pytest.raises(ValueError, match="negative") as error:
        _valid_grid(replace(grid, lost=Lost(-1, 0, 0, 0)), "bad")
    assert not isinstance(error.value, InvalidTileError)


def test_undersized_attention_is_a_tile_error_with_call_diagnostic():
    from types import SimpleNamespace
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
    from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
    from lightstream.core.analytical_geometry.spatial import Spatial

    grid = Spatial(3, 5, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    context = OperatorContext("attention", "small", (Operand("image"),), (),
                              (SpatialOperand("image", grid),),
                              SimpleNamespace(kernel_size=5, dilation=1))
    with pytest.raises(InvalidTileError, match="small") as error:
        NeighborhoodAttentionGeometry().forward(context)
    assert isinstance(error.value, UnsupportedGeometryError)


def test_provider_dependency_outside_valid_support_is_contract_error():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.operators.base import (
        BackwardGeometry, ForwardGeometry, GeometryOperator, Operand, OperandDependency,
    )
    from lightstream.core.registry import OperatorRegistration

    class Provider(GeometryOperator):
        def forward(self, context):
            grid = context.resolve(context.args[0]).grid
            return ForwardGeometry(replace(grid, lost=Lost(1, 0, 0, 0)) if context.call_id == "first" else grid)

        def backward(self, context, forward, output_lost):
            return BackwardGeometry((OperandDependency(context.operands[0].binding_id,
                                                        Lost(0, 0, 4, 0)),))

    registration = OperatorRegistration("method", "example", Provider())
    calls = (ForwardCall("first", "example", (Operand("image"),), (), ("image",), None, registration),
             ForwardCall("bad", "example", (Operand("first"),), (), ("first",), None, registration))
    geometry = build_forward_plan(calls, "image", (5, 7), 3, ("bad",), ("output",),
                                  ("tensor",), ((0,),))
    with pytest.raises(ValueError, match="bad.*misses valid") as error:
        propagate_backward(bind_forward_plan(geometry, calls), calls)
    assert not isinstance(error.value, InvalidTileError)


def test_resampled_merge_extent_is_tile_error_but_stride_is_structural():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
    from lightstream.core.analytical_geometry.operators.structural import MergeGeometry
    from lightstream.core.analytical_geometry.spatial import Spatial

    grid = Spatial(1, 1, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    def context(other):
        return OperatorContext("add", "join", (Operand("a"), Operand("b")), (),
                               (SpatialOperand("a", grid), SpatialOperand("b", other)))
    with pytest.raises(InvalidTileError, match="join"):
        MergeGeometry("add").forward(context(replace(grid, height=2, resampled=True)))
    with pytest.raises(UnsupportedGeometryError) as error:
        MergeGeometry("add").forward(context(replace(grid, height=2, stride=(2, 1), resampled=True)))
    assert not isinstance(error.value, InvalidTileError)


def test_reducer_resampled_extent_and_stride_errors_are_distinct():
    from dataclasses import replace
    from lightstream.core.analytical_geometry.forward import ForwardCall, build_forward_plan
    from lightstream.core.analytical_geometry.errors import InvalidTileError
    from lightstream.core.analytical_geometry.operators.base import ForwardGeometry, GeometryOperator, Operand
    from lightstream.core.registry import OperatorRegistration

    class GridRule(GeometryOperator):
        def forward(self, context):
            grid = context.resolve(context.args[0]).grid
            return ForwardGeometry(replace(grid, **dict(context.configuration)))

        def backward(self, context, forward, output_lost):
            raise AssertionError("not used")

    registration = OperatorRegistration("method", "grid", GridRule())
    def make_call(changes):
        return ForwardCall("changed", "grid", (Operand("image"),), (), ("image",),
                           tuple(changes.items()), registration)
    def build(changes):
        return build_forward_plan((make_call(changes),), "image", (8, 10), 3,
                                  ("image", "changed"), ("a", "b"),
                                  ("tensor",), ((0, 1),))
    with pytest.raises(InvalidTileError, match="b"):
        build({"height": 7, "resampled": True})
    with pytest.raises(ValueError, match="aligned") as error:
        build({"height": 7, "stride": (2, 1), "resampled": True})
    assert not isinstance(error.value, InvalidTileError)


def test_backward_rejects_stateful_string_dependency_id():
    from lightstream.core.analytical_geometry.forward import ForwardCall, bind_forward_plan, build_forward_plan
    from lightstream.core.analytical_geometry.operators.base import (
        BackwardGeometry, ForwardGeometry, GeometryOperator, Operand, OperandDependency,
    )
    from lightstream.core.registry import OperatorRegistration

    class StatefulString(str):
        pass

    class Provider(GeometryOperator):
        def forward(self, context):
            return ForwardGeometry(context.resolve(context.args[0]).grid)

        def backward(self, context, forward, output_lost):
            identifier = StatefulString("image")
            identifier.provider = self
            return BackwardGeometry((OperandDependency(identifier, output_lost),))

    call = ForwardCall("bad_id", "provider", (Operand("image"),), (), ("image",), None,
                       OperatorRegistration("method", "provider", Provider()))
    geometry = build_forward_plan((call,), "image", (8, 10), 3, ("bad_id",),
                                  ("output",), ("tensor",), ((0,),))
    with pytest.raises(ValueError, match="bad_id.*invalid backward operand"):
        propagate_backward(bind_forward_plan(geometry, (call,)), (call,))


def test_native_scalar_addition_has_only_the_spatial_dependency():
    class Network(nn.Module):
        def forward(self, image):
            if not isinstance(image, Proxy):
                raise AssertionError("symbolic tracing only")
            return (image + 1) * 2

    trace = trace_calls(Network(), default_registry())
    bound, calls = plan_resolved_trace(trace, (10, 10), 3)
    heads, records, image = propagate_backward(bound, calls)
    assert heads == (Lost(0, 0, 0, 0),)
    assert image == (trace.image, Lost(0, 0, 0, 0))
    assert len(records) == 2
    assert all(len(operands) == 1 for _, _, operands in records)


def test_external_backward_and_finalization_reject_mismatched_calls(monkeypatch):
    """Validate external calls without constructing a discarded binding."""
    from dataclasses import replace

    from lightstream.core.analytical_geometry import forward
    from lightstream.core.analytical_geometry.alignment import finalize_plan

    trace = trace_calls(nn.Sequential(nn.Identity()), default_registry())
    bound, calls = plan_resolved_trace(trace, (4, 4), 3)
    changed = (replace(calls[0], target="different"),)

    def forbidden(*args, **kwargs):
        raise AssertionError("validation must not construct a binding")

    monkeypatch.setattr(forward, "bind_forward_plan", forbidden)
    for action in (lambda: propagate_backward(bound, changed),
                   lambda: finalize_plan(bound, changed, (1, 1))):
        with pytest.raises(ValueError, match="cached forward call identity mismatch"):
            action()
    assert propagate_backward(bound, calls)[2][0] == trace.image
