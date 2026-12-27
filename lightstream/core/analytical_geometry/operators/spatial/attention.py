"""Local geometry for NCHW neighborhood attention.

This provider uses metadata only; backend-specific restrictions remain with
backend callers. A tile's edges are artificial unless the planner identifies
real image edges. The local rule conservatively loses queries at every edge;
the planner handles true boundaries when assigning output ownership.
"""

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError, UnsupportedTileError
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.rules import (
    neighborhood_attention_dependency_loss, neighborhood_attention_geometry, pair,
)


class NeighborhoodAttentionGeometry(GeometryOperator):
    """Preserve the grid and bound the queries' local neighborhoods.

    ``context.configuration`` supplies the wrapper's ``kernel_size`` and
    ``dilation`` attributes. The existing analytical rule supports NCHW,
    odd kernels and unit dilation. Backend-specific checks are not repeated.
    Borders count feature-grid positions and origin remains in doubled input
    coordinates. Backward dependencies include keys and values as well as
    queries, clipped to the actual input tile.
    """

    def _input_and_kernel(self, context):
        values = context.args + tuple(value for _, value in context.kwargs)
        bindings = [context.resolve(value) for value in values]
        bindings = [binding for binding in bindings if binding is not None]
        if len(bindings) != 1 or len(context.operands) != 1:
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "attention requires one spatial input",
                                           "supply one spatial operand")
        source = bindings[0].grid
        if source.layout != "NCHW":
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "attention requires NCHW layout",
                                           "supply an NCHW input")
        kernel = self._kernel(context)
        if source.height < kernel[0] or source.width < kernel[1]:
            raise UnsupportedTileError(context.target, context.call_id,
                                       "input grid is smaller than the neighborhood",
                                       "increase the tile size")
        return bindings[0], kernel

    @staticmethod
    def _kernel(context):
        config = context.configuration
        kernel = pair(config.kernel_size)
        dilation = pair(config.dilation)
        if dilation != (1, 1):
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "analytical neighborhood attention requires dilation 1",
                                           "use unit dilation")
        if (len(kernel) != 2 or any(not isinstance(k, int) or k <= 0 or k % 2 == 0
                                    for k in kernel)):
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "attention requires positive odd kernel sizes",
                                           "use a positive odd kernel on each axis")
        return tuple(kernel)

    version = 1

    def tile_rule(self, call):
        """Declare the odd neighborhood in query-grid positions."""
        return TileRule.neighborhood(self._kernel(call))

    def forward(self, context):
        """Return unchanged dimensions and conservative valid-query borders."""
        binding, kernel = self._input_and_kernel(context)
        return ForwardGeometry(neighborhood_attention_geometry(binding.grid, kernel),
                               size_metadata=kernel)

    def backward(self, context, forward, output_lost):
        """Map retained queries to their shifted input neighborhood envelope."""
        binding, kernel = self._input_and_kernel(context)
        lost = neighborhood_attention_dependency_loss(binding.grid, output_lost, kernel)
        return BackwardGeometry((OperandDependency(binding.binding_id, lost),))
