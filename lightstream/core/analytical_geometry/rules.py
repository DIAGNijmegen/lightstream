"""Spatial interval rules for local operators."""

from dataclasses import dataclass

from lightstream.core.geometry import Lost


@dataclass(frozen=True)
class Spatial:
    """Describe a feature grid and the invalid border on that grid.

    Origins use twice the input-pixel coordinate, allowing half-pixel centers
    to be represented exactly with integers.
    """

    height: int
    width: int
    channels: int
    stride: tuple
    origin: tuple
    lost: Lost
    layout: str = "NCHW"


def pair(value):
    """Convert a scalar spatial parameter to a height-width pair."""
    return value if isinstance(value, tuple) else (value, value)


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
    )


def add_geometry(a, b):
    """Compute the geometry of an elementwise sum on a shared grid.

    Parameters
    ----------
    a, b : Spatial
        Operand grids. The operands must agree on shape, channels, sampling
        stride, and origin. This rule assumes equal shapes without broadcasting.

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
    if (a.height, a.width, a.channels, a.stride, a.origin, a.layout) != (
        b.height, b.width, b.channels, b.stride, b.origin, b.layout
    ):
        raise ValueError("Residual inputs have incompatible spatial grids or shapes")
    return Spatial(
        a.height,
        a.width,
        a.channels,
        a.stride,
        a.origin,
        Lost(
            max(a.lost.top, b.lost.top),
            max(a.lost.left, b.lost.left),
            max(a.lost.bottom, b.lost.bottom),
            max(a.lost.right, b.lost.right),
        ),
        a.layout,
    )
