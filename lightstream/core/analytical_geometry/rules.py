"""Spatial interval rules for local operators."""

from dataclasses import dataclass, replace

from lightstream.core.geometry import Lost


class _OmittedPhase(tuple):
    """Legacy default, numerically zero until resolved at a provider boundary."""


_OMITTED_PHASE = _OmittedPhase((0, 0))


@dataclass(frozen=True)
class Spatial:
    """Describe a feature grid and the invalid border on that grid.

    Origins use twice the input-pixel coordinate, allowing half-pixel centers
    to be represented exactly with integers. Phase tracks whole-cell lattice
    shifts separately, in doubled input-pixel coordinates. Stride-one windows
    retain half-cell displacement; even decimation windows remove the half-cell
    displacement within a newly formed stride block.
    """

    height: int
    width: int
    channels: int
    stride: tuple
    origin: tuple
    lost: Lost
    layout: str = "NCHW"
    resampled: bool = False
    phase: tuple = _OMITTED_PHASE


def pair(value):
    """Convert a scalar spatial parameter to a height-width pair."""
    return value if isinstance(value, tuple) else (value, value)


def neighborhood_attention_geometry(source, kernel_size):
    """Keep queries whose centered windows fit in the valid tile interior.

    The stride-one, dilation-one operator preserves the feature grid. At an
    internal tile edge its shifted windows can differ from untiled execution.
    Adding the window radius on each side excludes those queries and any
    neighborhoods that touch an invalid input position.
    """
    radius_h, radius_w = (size // 2 for size in pair(kernel_size))
    lost = source.lost
    return replace(source, lost=Lost(
        lost.top + radius_h, lost.left + radius_w,
        lost.bottom + radius_h, lost.right + radius_w,
    ))


def neighborhood_attention_dependency_loss(source, lost, kernel_size):
    """Bound the input positions reached by a rectangle of retained queries.

    At an edge, shift the whole window into the feature grid. Window starts
    vary monotonically with the query, so the first and last query suffice.
    """
    def window_start(query, extent, kernel):
        return min(max(0, query - kernel // 2), extent - kernel)

    kernel_h, kernel_w = pair(kernel_size)
    top = window_start(lost.top, source.height, kernel_h)
    left = window_start(lost.left, source.width, kernel_w)
    bottom = source.height - kernel_h - window_start(
        source.height - lost.bottom - 1, source.height, kernel_h
    )
    right = source.width - kernel_w - window_start(
        source.width - lost.right - 1, source.width, kernel_w
    )
    return Lost(top, left, bottom, right)


def bilinear_scale(source, module):
    """Resolve a fixed integer upsample on an input-aligned output lattice."""
    if (module.mode != "bilinear" or module.align_corners or module.size is not None
            or module.scale_factor is None):
        raise ValueError("Analytical upsampling requires bilinear integer scale and align_corners=False")
    factors = pair(module.scale_factor)
    if any(factor < 1 or factor != int(factor) for factor in factors):
        raise ValueError("Analytical upsampling requires positive integer scales")
    scale = tuple(map(int, factors))
    if any(stride % factor for stride, factor in zip(source.stride, scale)):
        raise ValueError("Upsampling must produce integer input-relative output strides")
    return scale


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


def conv2d_geometry(source, module):
    """Compute the output grid and valid region of a convolution.

    Parameters
    ----------
    source : Spatial
        Input grid and its invalid borders, in input feature pixels.
    module : torch.nn.Conv2d
        Convolution supplying kernel size, stride, padding, dilation, and
        output channel count.

    Returns
    -------
    Spatial
        Output grid and the borders to discard at interior tile seams.

    Raises
    ------
    ValueError
        If padding is specified by a string or uses a nonzero padding mode.

    Examples
    --------
    A 3×3 convolution with stride 1 and padding 1 preserves an 8×8 tile's
    shape. With an entirely valid input, it loses one output pixel per edge
    because those windows reach past the tile into its neighbors.
    """
    if isinstance(module.padding, str) or module.padding_mode != "zeros":
        raise ValueError("Only explicit integer padding with the default padding mode is supported")
    return _propagate_spatial_window(
        source, module.kernel_size, module.stride, module.padding,
        module.dilation, module.out_channels,
    )


def max_pool2d_geometry(source, module):
    """Compute the output grid and valid region of max pooling.

    Parameters
    ----------
    source : Spatial
        Input grid and its invalid borders.
    module : torch.nn.MaxPool2d
        Pooling operator supplying the window size, stride, padding, and
        dilation. An unspecified stride defaults to the window size.

    Returns
    -------
    Spatial
        Output grid with the same channel count as the input. A window is
        valid when all its sampled positions are valid.

    Raises
    ------
    ValueError
        If the module returns indices or enables ceil mode.

    Examples
    --------
    Pool an 8×8 tile with a 2×2 window and stride 2. The output is 4×4.
    If the input's top row is invalid, the first row of pooling windows
    touches it and the output loses one row at the top.
    """
    if module.return_indices:
        raise ValueError("MaxPool return_indices is not supported")
    if module.ceil_mode:
        raise ValueError("ceil_mode pooling is not supported")
    stride = module.stride if module.stride is not None else module.kernel_size
    return _propagate_spatial_window(
        source, module.kernel_size, stride, module.padding,
        module.dilation, source.channels,
    )


def avg_pool2d_geometry(source, module):
    """Track complete input windows for floor-mode average pooling."""
    if module.ceil_mode:
        raise ValueError("AvgPool ceil_mode is not supported")
    stride = module.stride if module.stride is not None else module.kernel_size
    return _propagate_spatial_window(
        source, module.kernel_size, stride, module.padding, 1, source.channels,
    )


def _propagate_spatial_window(source, kernel, stride, padding, dilation, channels):
    """Find the first and last fully valid windows on each spatial axis.

    Parameters
    ----------
    source : Spatial
        Input grid and bounds of its valid interior.
    kernel, stride, padding, dilation : int or tuple of int
        Window parameters as scalars or height-width pairs. Padding is per
        side, so padding of 1 adds one position at each end of an axis.
    channels : int
        Channel count of the operator output.

    Returns
    -------
    Spatial
        Output size, sampling grid, and counts of output positions before
        the first valid window and after the last valid window.

    Notes
    -----
    Output position j starts its window at j * stride - padding. The first
    and last sampled input positions must both lie in the valid interval.
    For example, a width-3 window on a valid input interval from index 1
    through 6 can start at any index from 1 through 4.
    """
    kernel, stride, padding, dilation = map(pair, (kernel, stride, padding, dilation))
    sizes = (source.height, source.width)
    borders = (
        (source.lost.top, source.lost.bottom),
        (source.lost.left, source.lost.right),
    )
    out_sizes, losses, origins = [], [], []
    for axis in range(2):
        effective = dilation[axis] * (kernel[axis] - 1) + 1
        size = (sizes[axis] + 2 * padding[axis] - effective) // stride[axis] + 1
        # A window is valid when both ends lie inside the input's valid interval.
        first = max(0, -(-(borders[axis][0] + padding[axis]) // stride[axis]))
        last = min(
            size - 1,
            (sizes[axis] - borders[axis][1] + padding[axis] - effective) // stride[axis],
        )
        out_sizes.append(size)
        losses.append((first, size - 1 - last))
        # The doubled origin describes the center of the first sampling window.
        origins.append(
            source.origin[axis]
            + (effective - 1 - 2 * padding[axis]) * source.stride[axis]
        )

    return Spatial(
        *out_sizes,
        channels,
        tuple(source.stride[i] * stride[i] for i in range(2)),
        tuple(origins),
        Lost(losses[0][0], losses[1][0], losses[0][1], losses[1][1]),
        resampled=source.resampled,
        phase=tuple(source.phase[i] + (dilation[i] * (kernel[i] - 1) - 2 * padding[i]
                    - (int(stride[i] > 1) if dilation[i] * (kernel[i] - 1) % 2 else 0))
                    * source.stride[i] for i in range(2)),
    )


def merge_geometry(a, b):
    """Compute the valid region of an elementwise merge on a shared grid.

    Parameters
    ----------
    a, b : Spatial
        Operand grids. The operands must agree on shape, channels, sampling
        stride, and layout. The rule assumes equal shapes without broadcasting.
        Resampled branches are aligned by tensor index on the validated tile
        lattice, even if their input sampling windows have different centers.

    Returns
    -------
    Spatial
        The shared grid with the valid region restricted to positions where
        both operands are valid.

    Raises
    ------
    ValueError
        If the operands have incompatible grids or shapes.

    Examples
    --------
    If a residual branch loses three rows at the top and one at the bottom,
    and the shortcut loses one at the top and two at the bottom, their sum
    loses three at the top and two at the bottom.
    """
    same_grid = (a.height, a.width, a.channels, a.stride, a.layout) == (
        b.height, b.width, b.channels, b.stride, b.layout
    )
    resampled = a.resampled or b.resampled
    if not same_grid or a.phase != b.phase or (a.origin != b.origin and not resampled):
        raise ValueError("Elementwise inputs have incompatible spatial grids or shapes")
    return replace(
        a,
        lost=Lost(
            max(a.lost.top, b.lost.top),
            max(a.lost.left, b.lost.left),
            max(a.lost.bottom, b.lost.bottom),
            max(a.lost.right, b.lost.right),
        ),
        resampled=resampled,
    )


add_geometry = merge_geometry
