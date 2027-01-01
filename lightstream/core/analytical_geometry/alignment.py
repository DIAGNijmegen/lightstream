"""Alignment and replay bounds for inactive analytical plans.

All coordinates and steps are in input pixels; grid origins use twice those
coordinates. The caller supplies the graph constraints and one concrete grid.
"""

from dataclasses import replace
from math import lcm

from .backward import _propagate_backward_trusted, propagate_backward
from .errors import InvalidTileError


def forward_extent(grid):
    """Return the usable height and width of one output tile in input pixels."""
    rows = grid.height - grid.lost.top - grid.lost.bottom
    columns = grid.width - grid.lost.left - grid.lost.right
    return rows * grid.stride[0], columns * grid.stride[1]


def replay_alignment(geometry, head_bounds):
    """Return common replay period and safe step for every internal head.

    Grouped reducer payloads must already have intersected bounds. Forward
    validity and backward dependency envelopes have distinct semantics. The
    step cannot exceed the forward-valid interior or any stricter head bound.
    """
    grids = geometry.output_grids
    if not grids or len(grids) != len(head_bounds):
        raise ValueError("each internal head requires a dependency bound")
    period = list(geometry.required_input_alignment)
    if len(period) != 2 or any(type(x) is not int or x <= 0 for x in period):
        raise ValueError("alignment must be a positive height-width pair")
    for grid in grids:
        for axis in range(2):
            period[axis] = lcm(period[axis], grid.stride[axis])
    for group in geometry.reducer_groups:
        first = grids[group[0]]
        for index in group[1:]:
            other = grids[index]
            if first.phase != other.phase:
                raise ValueError("reducer payloads have incompatible grid phases")
            if (not (first.resampled or other.resampled) and
                    any((a - b) % (2 * stride) for a, b, stride in
                        zip(first.origin, other.origin, first.stride))):
                raise ValueError("reducer payloads have incompatible grid phases")
            if (first.height, first.width, first.layout) != (other.height, other.width, other.layout):
                raise ValueError("reducer payloads have incompatible grid shapes or layouts")
            if first.stride != other.stride:
                raise ValueError("reducer payloads have incompatible stride periods")
    limits = []
    for path, grid, bounds in zip(geometry.output_paths, grids, head_bounds):
        rows = grid.height - max(grid.lost.top, bounds.top) - max(grid.lost.bottom, bounds.bottom)
        columns = grid.width - max(grid.lost.left, bounds.left) - max(grid.lost.right, bounds.right)
        limits.append((rows * grid.stride[0], columns * grid.stride[1]))
        if any(limit < p for limit, p in zip(limits[-1], period)):
            raise InvalidTileError(f"{path}: no positive aligned replay step; "
                             f"available {limits[-1]} input pixels, period {tuple(period)}")
    step = tuple((min(values) // p) * p for values, p in zip(zip(*limits), period))
    return tuple(period), step


def finalize_plan(bound_plan, calls, minimum_tile_size):
    """Attach backward dependency data and replay bounds to a static plan.

    The minimum comes from the operator rules independently of this tile.
    Dependency borders are top, left, bottom, right grid positions.
    The returned input dependency is paired with its binding ID; neither it
    nor call metadata contains live modules or executable providers.
    """
    return _finalize_plan(bound_plan, calls, minimum_tile_size, propagate_backward)


def _finalize_trusted_plan(bound_plan, calls, minimum_tile_size):
    """Finalize calls bound immediately beforehand in this transaction."""
    return _finalize_plan(bound_plan, calls, minimum_tile_size, _propagate_backward_trusted)


def _finalize_plan(bound_plan, calls, minimum_tile_size, propagate):
    if (type(minimum_tile_size) is not tuple or len(minimum_tile_size) != 2 or
            any(type(value) is not int or value <= 0 for value in minimum_tile_size)):
        raise ValueError("minimum_tile_size must be a positive height-width pair")
    calls = tuple(calls)
    geometry = bound_plan.geometry
    # Upsampling must see complete source-grid cells at physical tile edges.
    # Use the same common period as replay, as in the legacy analytical path.
    if any(record.output.resampled for record in geometry.calls):
        period = list(geometry.required_input_alignment)
        for grid in geometry.output_grids:
            period = [lcm(a, b) for a, b in zip(period, grid.stride)]
        tile = (geometry.input_grids[0].height, geometry.input_grids[0].width)
        if any(size % unit for size, unit in zip(tile, period)):
            raise InvalidTileError(f"resampling tile {tile} must be divisible by {tuple(period)}")
    head_bounds, call_bounds, input_bounds = propagate(bound_plan, calls)
    period, step = replay_alignment(geometry, head_bounds)
    tile = (geometry.input_grids[0].height, geometry.input_grids[0].width)
    if any(size < unit for size, unit in zip(tile, period)):
        raise InvalidTileError(
            f"input tile {tile} must be at least replay period {period} "
            "to keep final tile origins aligned"
        )
    by_id = {call_id: (loss, operands) for call_id, loss, operands in call_bounds}

    def data(lost):
        return (lost.top, lost.left, lost.bottom, lost.right)

    records = []
    for call in geometry.calls:
        if call.call_id in by_id:
            loss, operands = by_id[call.call_id]
            metadata = call.metadata + (("dependency_loss", data(loss)),
                                        ("operand_dependencies", tuple(
                                            (name, data(border)) for name, border in operands)))
            call = replace(call, metadata=metadata)
        records.append(call)
    finished = replace(geometry, calls=tuple(records), minimum_tile_size=minimum_tile_size,
                       required_input_alignment=period, safe_step=step,
                       input_dependency=(input_bounds[0], data(input_bounds[1])))
    return finished, finished.input_dependency


def build_bounded_plan(factory, requested, upper, *, minimum_tile_size=None, requirements=None):
    """Bind one requested rectangle using a caller's existing forward factory.

    The upper argument remains a bound on the request. The factory need only
    handle the requested size. A precomputed requirement can reject it before
    binding. Otherwise the resolved graph supplies its own inverse rules.
    """
    for name, pair in (("requested", requested), ("upper", upper)):
        if (type(pair) is not tuple or len(pair) != 2 or
                any(type(value) is not int or value <= 0 for value in pair)):
            raise ValueError(f"{name} must be a positive height-width pair")
    if minimum_tile_size is not None and (
            type(minimum_tile_size) is not tuple or len(minimum_tile_size) != 2 or
            any(type(value) is not int or value <= 0 for value in minimum_tile_size)):
        raise ValueError("minimum_tile_size must be a positive height-width pair")
    if any(size > limit for size, limit in zip(requested, upper)):
        raise ValueError(f"requested tile {requested} exceeds search upper bound {upper}")
    if requirements is not None:
        requirements.check(requested)
    bound, calls = factory(requested)
    calls = tuple(calls)
    if requirements is None:
        from .requirements import derive_requirements

        geometry = bound.geometry
        image, heads = geometry.output_size_transforms[0]
        requirements = derive_requirements(calls, image, heads, geometry.output_paths,
                                           geometry.reducer_groups)
        requirements.check(requested)
    minimum = requirements.minimum_tile_size
    if minimum_tile_size is not None and minimum_tile_size != minimum:
        raise ValueError(f"supplied minimum {minimum_tile_size!r} does not match {minimum}")
    result, _ = finalize_plan(bound, calls, minimum)
    if result.required_input_alignment != requirements.required_input_alignment:
        raise ValueError("provider tile_rule disagrees with concrete replay alignment")
    return result
