"""Floor-mode pooling geometry built on shared window calculations."""

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError, UnsupportedTileError
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator,
    OperandDependency,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.operators.spatial.window import (
    window_dependency_loss, window_geometry,
)


def _parameter_pair(context, name, value, minimum):
    """Validate two integer spatial values before window arithmetic."""
    values = (value, value) if type(value) is int else value
    if (not isinstance(values, (tuple, list)) or len(values) != 2
            or any(type(item) is not int or item < minimum for item in values)):
        raise UnsupportedGeometryError(
            context.target, context.call_id, f"invalid pooling {name}: {value!r}",
            f"provide an integer or height-width pair with values at least {minimum}",
        )
    return tuple(values)


class PoolingGeometry(GeometryOperator):
    """Describe max or average pooling with fixed floor-mode windows.

    Parameters
    ----------
    mode : {"max", "average"}
        Max pooling supports dilation and rejects returned indices. Average
        pooling uses unit dilation. The context configuration is the module.
    """

    version = 2

    def __init__(self, mode):
        if mode not in ("max", "average"):
            raise ValueError("pool mode must be max or average")
        self.mode = mode

    def _input(self, context):
        inputs = [value for name, value in context.kwargs if name == "input"]
        if (len(context.args) > 1 or any(name != "input" for name, _ in context.kwargs)
                or len(inputs) > 1 or (context.args and inputs)
                or (not context.args and not inputs)):
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "pooling requires exactly one spatial input",
                                           "supply one positional input or input keyword")
        binding = context.resolve(context.args[0] if context.args else inputs[0])
        if binding is None or len(context.operands) != 1:
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "pooling requires exactly one spatial input",
                                           "bind exactly one spatial operand")
        if binding.grid.layout != "NCHW":
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "pooling requires NCHW layout",
                                           "supply an NCHW grid")
        return binding

    def _parameters(self, context):
        module = context.configuration
        if module.ceil_mode:
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "ceil_mode pooling is unsupported",
                                           "use floor-mode pooling")
        if self.mode == "max" and module.return_indices:
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "max pooling indices are unsupported",
                                           "disable return_indices")
        kernel = _parameter_pair(context, "kernel_size", module.kernel_size, 1)
        stride = _parameter_pair(context, "stride", kernel if module.stride is None else module.stride, 1)
        padding = _parameter_pair(context, "padding", module.padding, 0)
        dilation = _parameter_pair(context, "dilation", module.dilation if self.mode == "max" else 1, 1)
        if any(pad > size // 2 for pad, size in zip(padding, kernel)):
            raise UnsupportedGeometryError(
                context.target, context.call_id, "pooling padding exceeds half the kernel size",
                "reduce padding on each spatial axis",
            )
        return kernel, stride, padding, dilation

    def tile_rule(self, call):
        """Declare a floor-mode window in pooling input positions."""
        return TileRule.window(*self._parameters(call))

    def forward(self, context):
        source = self._input(context).grid
        kernel, stride, padding, dilation = self._parameters(context)
        output = window_geometry(source, kernel, stride, padding, dilation, source.channels)
        if (output.height <= 0 or output.width <= 0
                or output.lost.top + output.lost.bottom >= output.height
                or output.lost.left + output.lost.right >= output.width):
            raise UnsupportedTileError(
                context.target, context.call_id,
                f"pooling output grid {output.height}x{output.width} has no valid interior; loss {output.lost}",
                "increase the tile size or adjust the pooling window and padding",
            )
        return ForwardGeometry(output, (kernel, stride, padding, dilation), output.stride)

    def backward(self, context, forward, output_lost):
        binding = self._input(context)
        kernel, stride, padding, dilation = forward.size_metadata
        lost = window_dependency_loss(binding.grid, forward.output, output_lost,
                                      kernel, stride, padding, dilation)
        return BackwardGeometry((OperandDependency(binding.binding_id, lost),))

    def output_size(self, input_sizes, metadata):
        if len(input_sizes) != 1:
            raise ValueError("pooling requires one spatial input size")
        kernel, stride, padding, dilation = metadata
        return tuple((size + 2 * pad - dil * (window - 1) - 1) // step + 1
                     for size, window, step, pad, dil in
                     zip(input_sizes[0], kernel, stride, padding, dilation))
