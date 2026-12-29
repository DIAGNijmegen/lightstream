"""Data-only checks of the local operator extension contract."""

from dataclasses import replace

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.model_geometry import GridGeometry
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, Operand,
    OperandDependency, OperatorContext, SpatialOperand,
)
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.analytical_geometry.spatial import Spatial as ContractSpatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


class ScaleGeometry(GeometryOperator):
    """Example: multiply dimensions by a call-local height-width factor."""

    def forward(self, context):
        source = context.resolve(context.args[0]).grid
        factors = context.configuration
        return ForwardGeometry(
            replace(source, height=source.height * factors[0],
                    width=source.width * factors[1]),
            size_metadata=factors,
        )

    def backward(self, context, forward, output_lost):
        assert context.configuration == (1, 1)
        values = context.args + tuple(value for _, value in context.kwargs)
        resolved = (context.resolve(value) for value in values)
        ids = dict.fromkeys(item.binding_id for item in resolved if item is not None)
        return BackwardGeometry(tuple(OperandDependency(key, output_lost) for key in ids))

    def output_size(self, input_sizes, metadata):
        height, width = input_sizes[0]
        return height * metadata[0], width * metadata[1]


def grid():
    return Spatial(10, 14, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))


def test_spatial_alias_and_call_local_size_metadata():
    assert ContractSpatial is Spatial is GridGeometry
    provider = ScaleGeometry()
    operand = SpatialOperand("x", grid())
    first = OperatorContext("scale", "scale_1", (Operand("x"),), (), (operand,), (2, 3))
    second = OperatorContext("scale", "scale_2", (Operand("x"),), (), (operand,), (4, 1))
    first_result = provider.forward(first)
    second_result = provider.forward(second)
    assert provider.output_size(((10, 14),), first_result.size_metadata) == (20, 42)
    assert provider.output_size(((10, 14),), second_result.size_metadata) == (40, 14)
    assert provider.output_size(((10, 14),), first_result.size_metadata) == (20, 42)
    assert (first_result.output.height, first_result.output.width) == (20, 42)
    assert first.call_id != second.call_id


def test_scalar_and_two_spatial_operands_route_dependencies():
    provider = ScaleGeometry()
    x, y = SpatialOperand("x", grid()), SpatialOperand("y", grid())
    scalar = OperatorContext("add", "add_1", (Operand("x"), 3), (), (x,), (1, 1))
    pair = OperatorContext("add", "add_2", (Operand("x"), Operand("x")),
                           (("other", Operand("y")), ("again", Operand("x"))), (x, y), (1, 1))
    lost = Lost(1, 2, 3, 4)
    assert scalar.args[1] == 3
    assert pair.kwargs == (("other", Operand("y")), ("again", Operand("x")))
    assert provider.backward(scalar, provider.forward(scalar), lost).dependencies == (
        OperandDependency("x", lost),
    )
    assert provider.backward(pair, provider.forward(pair), lost).dependencies == (
        OperandDependency("x", lost), OperandDependency("y", lost),
    )


def test_actionable_error_names_call_assumption_and_remedy():
    context = OperatorContext("add", "add_2", (Operand("missing"),), (), ())
    with pytest.raises(UnsupportedGeometryError) as error:
        ScaleGeometry().forward(context)
    assert all(part in str(error.value) for part in (
        "add", "add_2", "exactly one spatial binding", "supply a unique binding",
    ))
