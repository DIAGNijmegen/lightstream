"""Local integer interpolation geometry for tile planning.

Border counts are grid positions, while strides and alignment are in input
pixels. Replay must add contributions from overlapping dependency envelopes;
those envelopes are not exclusive ownership of input gradients.
"""

from dataclasses import replace
from math import isfinite

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.geometry import Lost


def bilinear_geometry(source, scale):
    """Find valid queries for the half-pixel map (j + 0.5) / scale - 0.5.

    The logical output grid starts at index zero on the source grid. The
    half-pixel offset affects which taps a query reads and its valid borders.
    """
    h, w = scale
    lost = source.lost
    return replace(
        source, height=source.height * h, width=source.width * w,
        stride=(source.stride[0] // h, source.stride[1] // w),
        resampled=source.resampled or scale != (1, 1),
        lost=Lost(lost.top * h + h // 2, lost.left * w + w // 2,
                  lost.bottom * h + h // 2, lost.right * w + w // 2),
    )


def bilinear_dependency_loss(source, lost, scale):
    """Return the input border outside the retained outputs' nonzero taps."""
    def unused_border(output_lost, factor, extent):
        # Floor the first query's input coordinate. Reflection gives the
        # same formula for the far side. Clamp to model edge replication.
        return min(extent - 1, max(0, (2 * output_lost + 1 - factor) // (2 * factor)))

    h, w = scale
    return Lost(unused_border(lost.top, h, source.height),
                unused_border(lost.left, w, source.width),
                unused_border(lost.bottom, h, source.height),
                unused_border(lost.right, w, source.width))


class InterpolationGeometry(GeometryOperator):
    """Describe fixed integer nearest or half-pixel bilinear upsampling.

    Configuration is ``(mode, scale_factor, align_corners)``; the scale is
    an integer or height-width pair. Explicit output sizes and fractional
    scales cannot supply a fixed tile-local size transform.
    """

    version = 1

    def _parameters(self, context):
        try:
            mode, factor, corners = context.configuration
        except (TypeError, ValueError):
            self._error(context, "configuration must contain mode, scale and align_corners")
        if mode not in ("nearest", "bilinear"):
            self._error(context, "only nearest and bilinear interpolation are supported")
        if (mode == "nearest" and corners is not None) or (mode == "bilinear" and corners not in (None, False)):
            self._error(context, "corner alignment is incompatible with tiled interpolation")
        factors = factor if isinstance(factor, tuple) else (factor, factor)
        if len(factors) != 2 or any(type(value) not in (int, float) or not isfinite(value) or value < 1 or value != int(value) for value in factors):
            self._error(context, "scale must be a positive integer or height-width pair")
        return mode, tuple(int(value) for value in factors)

    def tile_rule(self, call):
        """Declare the integer scale and half-pixel support before stride binding."""
        mode, scale = self._parameters(call)
        return TileRule.upsample(scale, bilinear=mode == "bilinear")

    def forward(self, context):
        source = self._source(context)
        mode, scale = self._parameters(context)
        if any(stride % value for stride, value in zip(source.grid.stride, scale)):
            self._error(context, "scale must divide each input grid stride")
        grid = source.grid
        if mode == "bilinear":
            output = bilinear_geometry(grid, scale)
        else:
            h, w = scale
            lost = grid.lost
            output = replace(grid, height=grid.height * h, width=grid.width * w,
                             stride=(grid.stride[0] // h, grid.stride[1] // w),
                             lost=Lost(lost.top * h, lost.left * w,
                                       lost.bottom * h, lost.right * w),
                             resampled=grid.resampled or scale != (1, 1))
        # Tuple metadata is data-only and retains both stride conventions.
        metadata = (mode, scale, grid.stride, output.stride)
        return ForwardGeometry(output, metadata, grid.stride)

    def backward(self, context, forward, output_lost):
        source = self._source(context)
        mode, scale, _, _ = forward.size_metadata
        if mode == "bilinear":
            lost = bilinear_dependency_loss(source.grid, output_lost, scale)
        else:
            h, w = scale
            lost = Lost(output_lost.top // h, output_lost.left // w,
                        output_lost.bottom // h, output_lost.right // w)
        return BackwardGeometry((OperandDependency(source.binding_id, lost),))

    def output_size(self, input_sizes, metadata):
        """Scale one image's height and width using call-local metadata."""
        if len(input_sizes) != 1:
            raise ValueError("Interpolation output_size requires one spatial input")
        _, scale, _, _ = metadata
        height, width = input_sizes[0]
        return height * scale[0], width * scale[1]

    @staticmethod
    def _source(context):
        inputs = [value for name, value in context.kwargs if name == "input"]
        if len(inputs) > 1 or (context.args and inputs):
            raise UnsupportedGeometryError(
                context.target, context.call_id, "input is bound more than once",
                "supply the spatial input once, positionally or by keyword",
            )
        if not context.args and not inputs:
            InterpolationGeometry._error(context, "one spatial input is required")
        source = context.resolve(context.args[0] if context.args else inputs[0])
        if source is None or len(context.operands) != 1:
            InterpolationGeometry._error(context, "one spatial input is required")
        return source

    @staticmethod
    def _error(context, assumption):
        raise UnsupportedGeometryError(
            context.target, context.call_id, assumption,
            "supply a fixed integer scale and supported corner settings",
        )
