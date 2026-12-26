"""Floor-mode pooling geometry built on shared window calculations."""

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, Operand,
    OperandDependency,
)
from lightstream.core.analytical_geometry.operators.spatial.window import (
    window_dependency_loss, window_geometry,
)
from lightstream.core.analytical_geometry.rules import pair


class PoolingGeometry(GeometryOperator):
    """Describe max or average pooling with fixed floor-mode windows.

    Parameters
    ----------
    mode : {"max", "average"}
        Max pooling supports dilation and rejects returned indices. Average
        pooling uses unit dilation. The context configuration is the module.
    """

    version = 1

    def __init__(self, mode):
        if mode not in ("max", "average"):
            raise ValueError("pool mode must be max or average")
        self.mode = mode

    def _input(self, context):
        values = context.args + tuple(value for _, value in context.kwargs)
        references = [value for value in values if isinstance(value, Operand)]
        if len(references) != 1 or len(context.operands) != 1:
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "pooling requires one spatial input",
                                           "bind exactly one spatial operand")
        binding = context.resolve(references[0])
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
        return tuple(map(pair, (module.kernel_size,
                                module.stride if module.stride is not None else module.kernel_size,
                                module.padding,
                                module.dilation if self.mode == "max" else 1)))

    def forward(self, context):
        source = self._input(context).grid
        kernel, stride, padding, dilation = self._parameters(context)
        output = window_geometry(source, kernel, stride, padding, dilation, source.channels)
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
