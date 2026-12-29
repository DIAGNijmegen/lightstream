"""Convolution window geometry, independent of streaming execution."""

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError, UnsupportedTileError
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.operators.spatial.window import (
    window_dependency_loss, window_geometry,
)
from lightstream.core.analytical_geometry.spatial import pair


class ConvolutionGeometry(GeometryOperator):
    """Describe a convolution using its module-like configuration.

    Configuration supplies kernel_size, stride, padding, dilation,
    padding_mode and out_channels. Metadata stores local stride separately
    from the output grid stride: replay needs stride relative to its input.
    Borders count positions on their own grids; origins are doubled input
    coordinates. Dependency envelopes may overlap and are not ownership.
    """

    version = 1

    def _parameters(self, context):
        config = context.configuration
        if isinstance(config.padding, str) or config.padding_mode != "zeros":
            self._error(context, "only explicit integer padding with zero padding mode is supported")
        kernel, stride, padding, dilation = map(
            pair, (config.kernel_size, config.stride, config.padding, config.dilation)
        )
        for name, value, minimum in (("kernel", kernel, 1), ("stride", stride, 1),
                                     ("padding", padding, 0), ("dilation", dilation, 1)):
            if len(value) != 2 or any(type(item) is not int or item < minimum for item in value):
                self._error(context, f"{name} must be a valid integer height-width pair")
        return tuple(kernel), tuple(stride), tuple(padding), tuple(dilation)

    def tile_rule(self, call):
        """Declare the convolution stride in positions on its immediate input."""
        return TileRule.window(*self._parameters(call))

    def forward(self, context):
        """Calculate the output grid and serializable window parameters."""
        source = self._source(context)
        if source.grid.layout != "NCHW":
            self._error(context, "convolution requires NCHW layout")
        kernel, stride, padding, dilation = self._parameters(context)
        output = window_geometry(source.grid, kernel, stride, padding, dilation,
                                 context.configuration.out_channels)
        lost = output.lost
        if (output.height <= lost.top + lost.bottom or
                output.width <= lost.left + lost.right):
            raise UnsupportedTileError(context.target, context.call_id,
                f"convolution has an empty valid interior: input "
                f"{source.grid.height}x{source.grid.width} invalid {source.grid.lost}; "
                f"output {output.height}x{output.width} invalid {lost}",
                "increase the tile size or adjust the convolution parameters")
        metadata = (kernel, stride, padding, dilation, source.grid.stride)
        return ForwardGeometry(output, metadata, output.stride)

    def backward(self, context, forward, output_lost):
        """Map retained output positions to an input-grid dependency envelope."""
        source = self._source(context)
        kernel, stride, padding, dilation, _ = forward.size_metadata
        lost = window_dependency_loss(source.grid, forward.output, output_lost,
                                      kernel, stride, padding, dilation)
        return BackwardGeometry((OperandDependency(source.binding_id, lost),))

    def output_size(self, input_sizes, metadata):
        """Evaluate output height and width for a full image."""
        if len(input_sizes) != 1:
            raise ValueError("Convolution output_size requires one spatial input")
        kernel, stride, padding, dilation, _ = metadata
        return tuple((size + 2 * pad - dil * (ker - 1) - 1) // step + 1
                     for size, ker, step, pad, dil in
                     zip(input_sizes[0], kernel, stride, padding, dilation))

    @staticmethod
    def _source(context):
        inputs = [value for name, value in context.kwargs if name == "input"]
        if (len(context.args) > 1 or any(name != "input" for name, _ in context.kwargs)
                or len(inputs) > 1 or (context.args and inputs)
                or (not context.args and not inputs)):
            ConvolutionGeometry._error(context, "supply exactly one spatial input")
        source = context.resolve(context.args[0] if context.args else inputs[0])
        if source is None or len(context.operands) != 1:
            ConvolutionGeometry._error(context, "supply exactly one spatial input")
        return source

    @staticmethod
    def _error(context, assumption):
        raise UnsupportedGeometryError(context.target, context.call_id, assumption,
                                       "use a supported convolution and a larger tile if needed")
