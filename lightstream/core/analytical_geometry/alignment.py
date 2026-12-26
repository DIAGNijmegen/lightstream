"""Alignment and replay bounds for inactive analytical plans.

All coordinates and steps are in input pixels; grid origins use twice those
coordinates. The caller supplies newly propagated plans for candidate sizes.
"""

from math import lcm


def replay_alignment(geometry, head_bounds):
    """Return common replay period and safe step for every internal head.

    Grouped reducer payloads must already have intersected bounds. Forward
    validity and backward dependency envelopes have distinct semantics: only
    the former determines output ownership and therefore replay coverage.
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
            if any((a - b) % (2 * stride) for a, b, stride in
                   zip(first.origin, other.origin, first.stride)):
                raise ValueError("reducer payloads have incompatible grid phases")
            if first.stride != other.stride:
                raise ValueError("reducer payloads have incompatible stride periods")
    limits = []
    for path, grid in zip(geometry.output_paths, grids):
        valid = (grid.height - grid.lost.top - grid.lost.bottom,
                 grid.width - grid.lost.left - grid.lost.right)
        limits.append(tuple(n * s for n, s in zip(valid, grid.stride)))
        if any(limit < p for limit, p in zip(limits[-1], period)):
            raise ValueError(f"{path}: no positive aligned replay step; "
                             f"available {limits[-1]} input pixels, period {tuple(period)}")
    step = tuple((min(values) // p) * p for values, p in zip(zip(*limits), period))
    return tuple(period), step


def minimum_rectangular_tile(evaluate, upper, period):
    """Find a componentwise minimum valid aligned tile within a finite bound.

    ``evaluate`` returns False only for a tile too small for replay. Structural
    and provider errors must propagate to the caller.
    Enumerating candidates avoids assuming monotonicity of custom size rules.
    An incomparable set of valid minima is rejected rather than misreported
    as a unique rectangle. The caller supplies a known valid upper bound.
    """
    for name, pair in (("upper", upper), ("period", period)):
        if len(pair) != 2 or any(type(x) is not int or x <= 0 for x in pair):
            raise ValueError(f"{name} must be a positive height-width pair")
    valid = []
    for height in range(period[0], upper[0] + 1, period[0]):
        for width in range(period[1], upper[1] + 1, period[1]):
            if evaluate((height, width)):
                valid.append((height, width))
    if not valid:
        raise ValueError(f"no valid aligned tile within {upper} and period {period}")
    minimum = (min(size[0] for size in valid), min(size[1] for size in valid))
    if minimum not in valid:
        raise ValueError("valid tile sizes have incompatible rectangular minima")
    return minimum