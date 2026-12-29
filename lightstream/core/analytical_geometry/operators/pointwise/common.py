"""Stateless geometry for unary operations that do not mix spatial positions."""

from dataclasses import replace

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, Operand,
    OperandDependency,
)


def spatial_input(context):
    """Resolve the single spatial input, including a keyword-bound input."""
    values = context.args + tuple(value for _, value in context.kwargs)
    references = tuple(value for value in values if isinstance(value, Operand))
    if len(references) != 1 or len(context.operands) != 1:
        raise UnsupportedGeometryError(
            context.target, context.call_id, "expected one spatial input",
            "bind exactly one spatial operand",
        )
    return context.resolve(references[0])


class PointwiseGeometry(GeometryOperator):
    """Preserve the input grid after an optional call-local validator.

    Parameters
    ----------
    validate : callable, optional
        Called with the context and input grid. It must raise an actionable
        error for configurations that can mix or invalidate tile positions.
    """

    version = 1

    def __init__(self, validate=None):
        self.validate = validate

    @property
    def geometry_independent(self):
        """Whether this exact unvalidated provider needs no module options."""
        return type(self) is PointwiseGeometry and self.validate is None

    def tile_rule(self, call):
        """Preserve both spatial axes, including for channel-only linear maps."""
        return TileRule.identity()

    def forward(self, context):
        source = spatial_input(context)
        if self.validate is not None:
            self.validate(context, source.grid)
        return ForwardGeometry(source.grid)

    def backward(self, context, forward, output_lost):
        source = spatial_input(context)
        return BackwardGeometry((OperandDependency(source.binding_id, output_lost),))


class LinearGeometry(PointwiseGeometry):
    """Apply Linear to a trailing channel axis without changing spatial support."""

    def forward(self, context):
        source = spatial_input(context)
        module = context.configuration
        if source.grid.layout[-1:] != "C" or source.grid.channels != module.in_features:
            raise UnsupportedGeometryError(
                context.target, context.call_id,
                "Linear requires a matching trailing channel axis",
                "place channels last and match in_features to the input channels",
            )
        return ForwardGeometry(replace(source.grid, channels=module.out_features))
