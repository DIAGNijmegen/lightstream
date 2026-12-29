"""Geometry for elementwise merges and spatial axis permutations.

Contexts bind binary arguments as ``input`` and ``other`` or positionally.
A static channel scale is represented by its shape tuple, never tensor data.
"""

from dataclasses import replace
from math import prod

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError, UnsupportedTileError
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, Operand,
    OperandDependency,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.geometry import Lost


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


def _error(context, assumption, remedy):
    raise UnsupportedGeometryError(context.target, context.call_id, assumption, remedy)


def _binary(context):
    keywords = dict(context.kwargs)
    if len(keywords) != len(context.kwargs) or any(k not in ("input", "other") for k in keywords):
        _error(context, "invalid merge arguments", "bind input and other once")
    if len(context.args) > 2:
        _error(context, "invalid merge arguments", "bind exactly two operands")
    values = []
    for index, name in enumerate(("input", "other")):
        if index < len(context.args):
            if name in keywords:
                _error(context, "duplicate merge argument", "bind each argument once")
            values.append(context.args[index])
        elif name in keywords:
            values.append(keywords[name])
        else:
            _error(context, "missing merge argument", "bind input and other")
    return values


class MergeGeometry(GeometryOperator):
    """Merge two aligned grids, or a grid and a supported constant.

    Parameters
    ----------
    mode : {"add", "multiply"}
        Both operations accept numeric scalars and static shapes broadcasting
        only over channels.
    """

    version = 1

    def __init__(self, mode):
        if mode not in ("add", "multiply"):
            raise ValueError("mode must be add or multiply")
        self.mode = mode

    def tile_rule(self, call):
        """Intersect distinct spatial branches, counting a repeated input once."""
        return TileRule.merge() if len(call.input_ids) > 1 else TileRule.identity()

    def forward(self, context):
        values = _binary(context)
        bindings = [context.resolve(value) for value in values]
        spatial = [binding for binding in bindings if binding is not None]
        if len(spatial) == 2:
            a, b = (binding.grid for binding in spatial)
            structural = (a.phase != b.phase or (a.channels, a.stride, a.layout) != (b.channels, b.stride, b.layout)
                          or (a.origin != b.origin and not (a.resampled or b.resampled)))
            if (not structural and (a.resampled or b.resampled)
                    and (a.height, a.width) != (b.height, b.width)):
                raise UnsupportedTileError(context.target, context.call_id,
                    "resampled merge inputs have different tile extents",
                    "choose a tile size aligned to the resampling period")
            try:
                output = merge_geometry(spatial[0].grid, spatial[1].grid)
            except ValueError as error:
                raise UnsupportedGeometryError(
                    context.target, context.call_id, str(error),
                    "use matching shapes, channels, layout and aligned spatial grids",
                ) from error
        elif len(spatial) == 1:
            output = spatial[0].grid
            constant = values[bindings.index(None)]
            if type(constant) in (int, float):
                valid = True
            elif isinstance(constant, tuple):
                allowed = tuple(output.channels if axis == "C" else 1 for axis in output.layout)
                valid = len(constant) <= len(allowed) and all(
                    type(size) is int and size in (1, limit)
                    for size, limit in zip(reversed(constant), reversed(allowed))
                )
            else:
                valid = False
            if not valid:
                _error(context, "unsupported merge constant or broadcast",
                       "use a scalar or a channel-only constant")
        else:
            _error(context, "merge needs a spatial operand", "bind at least one spatial input")
        return ForwardGeometry(output)

    def backward(self, context, forward, output_lost):
        bindings = (context.resolve(value) for value in _binary(context))
        ids = dict.fromkeys(binding.binding_id for binding in bindings if binding is not None)
        return BackwardGeometry(tuple(OperandDependency(key, output_lost) for key in ids))

    def output_size(self, input_sizes, metadata):
        if not input_sizes or any(size != input_sizes[0] for size in input_sizes):
            raise ValueError("Merge requires matching spatial input sizes")
        return input_sizes[0]


class PermuteGeometry(GeometryOperator):
    """Permute the four named axes while preserving the spatial grid.

    Configuration contains the resolved axis permutation. Height and width
    remain semantic grid dimensions; lost borders remain on their own axes.
    """

    version = 1

    def tile_rule(self, call):
        """Keep semantic height and width when their physical positions change."""
        return TileRule.identity()

    def forward(self, context):
        values = context.args + tuple(value for _, value in context.kwargs)
        refs = [value for value in values if isinstance(value, Operand)]
        if len(refs) != 1 or len(context.operands) != 1:
            _error(context, "permutation requires one spatial input", "bind one spatial operand")
        source = context.resolve(refs[0]).grid
        axes = context.configuration
        if not isinstance(axes, (tuple, list)) or len(axes) != 4 or any(type(axis) is not int for axis in axes) or sorted(axes) != [0, 1, 2, 3]:
            _error(context, "expected a static 4D axis permutation", "provide each axis from 0 to 3 once")
        return ForwardGeometry(replace(source, layout="".join(source.layout[axis] for axis in axes)))

    def backward(self, context, forward, output_lost):
        refs = [value for value in context.args + tuple(value for _, value in context.kwargs)
                if isinstance(value, Operand)]
        binding = context.resolve(refs[0])
        return BackwardGeometry((OperandDependency(binding.binding_id, output_lost),))


def reshape_constant(context, shape, dimensions):
    """Infer a static constant shape without allocating a tensor.

    A single -1 may infer an integral size. This helper is for nonspatial
    constants only; reshaping a spatial grid can mix tile positions.
    """
    if len(dimensions) == 1 and isinstance(dimensions[0], (tuple, list)):
        dimensions = tuple(dimensions[0])
    if any(type(size) is not int or size < -1 for size in dimensions) or dimensions.count(-1) > 1:
        _error(context, "expected a static tensor reshape", "supply integer dimensions with at most one -1")
    known = prod(size for size in dimensions if size != -1)
    total = prod(shape)
    if -1 in dimensions and known > 0 and total % known == 0:
        return tuple(total // known if size == -1 else size for size in dimensions)
    if -1 not in dimensions and known == total:
        return tuple(dimensions)
    _error(context, "incompatible static tensor reshape", "preserve the number of constant elements")
