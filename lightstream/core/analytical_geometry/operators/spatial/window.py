"""Integer window geometry shared by convolution and pooling providers.

The legacy rules remain in use until their providers are migrated. These
helpers preserve their formulas without depending on FX or the engine.
"""

from lightstream.core.analytical_geometry.rules import Spatial, pair
from lightstream.core.geometry import Lost


def window_geometry(source, kernel, stride, padding, dilation, channels):
    """Return the output grid and invalid borders for a floor-mode window.

    Parameters are scalars or height-width pairs; padding is per side. Input
    and output losses count positions on their respective grids. Origins are
    twice the input-pixel coordinate, including half-pixel window centers.
    Only windows wholly inside the valid input interval are retained.
    """
    kernel, stride, padding, dilation = map(pair, (kernel, stride, padding, dilation))
    sizes = (source.height, source.width)
    borders = ((source.lost.top, source.lost.bottom),
               (source.lost.left, source.lost.right))
    out_sizes, losses, origins = [], [], []
    for axis in range(2):
        effective = dilation[axis] * (kernel[axis] - 1) + 1
        size = (sizes[axis] + 2 * padding[axis] - effective) // stride[axis] + 1
        first = max(0, -(-(borders[axis][0] + padding[axis]) // stride[axis]))
        last = min(size - 1,
                   (sizes[axis] - borders[axis][1] + padding[axis] - effective)
                   // stride[axis])
        out_sizes.append(size)
        losses.append((first, size - 1 - last))
        origins.append(source.origin[axis]
                       + (effective - 1 - 2 * padding[axis]) * source.stride[axis])
    return Spatial(
        *out_sizes, channels,
        tuple(source.stride[i] * stride[i] for i in range(2)),
        tuple(origins),
        Lost(losses[0][0], losses[1][0], losses[0][1], losses[1][1]),
        resampled=source.resampled,
        phase=tuple(source.phase[i] + (dilation[i] * (kernel[i] - 1) - 2 * padding[i]
                    - (int(stride[i] > 1) if dilation[i] * (kernel[i] - 1) % 2 else 0))
                    * source.stride[i] for i in range(2)),
    )


def window_dependency_loss(source, output, lost, kernel, stride, padding, dilation):
    """Return input-grid borders outside the retained outputs' envelope.

    ``lost`` counts discarded output positions on each side. The envelope
    bounds sampled input positions, including gaps between dilated taps, and
    is clipped to the input extent. Stride here is relative to the input grid.
    """
    kernel, stride, padding, dilation = map(pair, (kernel, stride, padding, dilation))
    sizes = (source.height, source.width)
    output_sizes = (output.height, output.width)
    borders = ((lost.top, lost.bottom), (lost.left, lost.right))
    result = []
    for axis in range(2):
        effective = dilation[axis] * (kernel[axis] - 1) + 1
        start = max(0, borders[axis][0] * stride[axis] - padding[axis])
        stop = min(sizes[axis],
                   (output_sizes[axis] - borders[axis][1] - 1) * stride[axis]
                   - padding[axis] + effective)
        result.append((start, sizes[axis] - stop))
    return Lost(result[0][0], result[1][0], result[0][1], result[1][1])
