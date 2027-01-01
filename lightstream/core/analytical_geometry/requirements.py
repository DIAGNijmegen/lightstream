"""Derive replay requirements without evaluating candidate image rectangles.

Each axis carries the first usable query and its input spacing. A reverse pass
asks for an exclusive valid end on each grid. Requirements from different
users combine by maximum, so a shared subgraph is visited once in each pass.
"""

from dataclasses import dataclass, replace
from math import lcm

from .alignment import forward_extent
from .errors import InvalidTileError, UnsupportedGeometryError
from .operators.sizing import TileRule
from .operators.spatial.window import window_phase_shift


def _ceil(value, unit):
    return -(-value // unit)


@dataclass(frozen=True)
class AxisLimit:
    """Explain one lower bound in input pixels for a public output path."""

    path: str
    call_id: str
    first: int
    count: int
    stride: int
    minimum: int


@dataclass(frozen=True)
class TileRequirements:
    """Data-only lower bounds, replay periods and restrictions on tile extents."""

    minimum_tile_size: tuple[int, int]
    required_input_alignment: tuple[int, int]
    tile_multiple: tuple[int, int]
    limits: tuple[AxisLimit, AxisLimit]

    @property
    def minimum_square_tile_size(self):
        """Return the least square satisfying both independent axes."""
        unit = lcm(*self.tile_multiple)
        return _ceil(max(self.minimum_tile_size), unit) * unit

    def check(self, tile):
        """Check both dimensions before allocating the concrete plan."""
        if (type(tile) is not tuple or len(tile) != 2 or
                any(type(n) is not int or n < 1 for n in tile)):
            raise ValueError("tile must be a positive height-width pair")
        for axis, name in enumerate(("height", "width")):
            size, lower = tile[axis], self.minimum_tile_size[axis]
            unit = self.tile_multiple[axis]
            if size < lower or size % unit:
                limit = self.limits[axis]
                raise InvalidTileError(
                    f"{limit.path} ({limit.call_id}): tile {name} {size} requires at least {lower} "
                    f"and a multiple of {unit}; next valid {name} {_ceil(max(size, lower), unit) * unit}"
                )

    def explain(self, geometry=None):
        """Report analytical limits and optional finalized tile measurements.

        Parameters
        ----------
        geometry : ModelGeometry, optional
            The finalized geometry for this graph and requested tile.

        Returns
        -------
        str
            Per-axis input bounds and, when available, concrete output crops
            in grid positions and replay steps in input pixels.
        """
        lines = []
        for axis, name in enumerate(("height", "width")):
            minimum = self.minimum_tile_size[axis]
            unit = self.tile_multiple[axis]
            period = self.required_input_alignment[axis]
            limit = self.limits[axis]
            preceding = minimum - unit
            blocker = (
                f"The preceding aligned {name} {preceding} falls below the required input extent {limit.minimum}."
                if preceding else f"There is no smaller positive aligned {name}."
            )
            detail = (f"{limit.path} at {limit.call_id} declares a minimum input extent of {limit.minimum}."
                      if limit.count == 0 else
                      f"{limit.path} at {limit.call_id} needs {limit.count} usable positions from "
                      f"index {limit.first} at stride {limit.stride}.")
            lines.append(
                f"{name}: minimum {minimum} input pixels, replay period {period}, tile multiple {unit}. "
                f"{detail} {blocker}"
            )
        if geometry is not None:
            lines.extend(_replay_lines(geometry))
        return "\n".join(lines)


def _replay_lines(geometry):
    """Explain forward ownership and replay from the finalized plan."""
    source, = geometry.input_grids
    _, heads = geometry.output_size_transforms[0]

    def named(crop):
        return (f"Lost(top={crop[0]}, left={crop[1]}, "
                f"bottom={crop[2]}, right={crop[3]})")

    def arithmetic(grid, crop):
        return (f"height {grid.height} - {crop[0]} - {crop[2]} = "
                f"{grid.height - crop[0] - crop[2]} output positions at stride {grid.stride[0]}; "
                f"width {grid.width} - {crop[1]} - {crop[3]} = "
                f"{grid.width - crop[1] - crop[3]} output positions at stride {grid.stride[1]} "
                "input pixels per position")

    yield f"Tile {(source.height, source.width)} input pixels, safe_step {geometry.safe_step}."
    bounds = []
    for path, head, grid in zip(geometry.output_paths, heads, geometry.output_grids):
        lost = grid.lost
        crop = (lost.top, lost.left, lost.bottom, lost.right)
        span = forward_extent(grid)
        bounds.append(span)
        yield (
            f"{path} at {head}: grid {(grid.height, grid.width)}, "
            f"interior crop (top, left, bottom, right) {crop} output positions, "
            f"stride {grid.stride}, forward bound {span} input pixels. "
            f"Forward output border {named(crop)}; {arithmetic(grid, crop)}."
        )
    for group in geometry.reducer_groups:
        if len(group) > 1:
            # A terminal reduction can only combine sites usable by every payload.
            common = tuple(max(getattr(geometry.output_grids[i].lost, side) for i in group)
                           for side in ("top", "left", "bottom", "right"))
            yield (f"Reducer payloads {group} share interior crop {common} output positions. "
                   f"Common border {named(common)}.")
            for index in group:
                grid = geometry.output_grids[index]
                bounds[index] = ((grid.height - common[0] - common[2]) * grid.stride[0],
                                 (grid.width - common[1] - common[3]) * grid.stride[1])
                yield f"{geometry.output_paths[index]} common usable span: {arithmetic(grid, common)}."
    if geometry.input_dependency is not None:
        binding, dependency = geometry.input_dependency
        yield f"Input dependency envelope at {binding}: {named(dependency)} input positions."
    replay = (0, 0, max(0, source.height - geometry.safe_step[0]),
              max(0, source.width - geometry.safe_step[1]))
    yield f"Input replay border: {named(replay)} input positions (tile extent minus safe step)."
    for axis, name in enumerate(("height", "width")):
        bound = min(span[axis] for span in bounds)
        owners = ", ".join(
            f"{path} at {head}" for path, head, span in zip(geometry.output_paths, heads, bounds)
            if span[axis] == bound
        )
        period = geometry.required_input_alignment[axis]
        yield (
            f"{name} step limited by {owners}: {bound} rounded down to a multiple of "
            f"{period} gives {geometry.safe_step[axis]} input pixels."
        )


@dataclass(frozen=True)
class _Grid:
    """First usable position, input spacing and nominal size offset at phase zero."""

    first: int = 0
    stride: int = 1
    offset: int = 0
    origin: int = 0
    resampled: bool = False
    phase: int = 0


def _transform(source, stage, axis, name):
    """Propagate the leading border and the exact aligned shape intercept."""
    start, jump, bias, origin, sampled, phase = (
        source.first, source.stride, source.offset, source.origin, source.resampled, source.phase
    )
    if stage.kind == "window":
        step, pad = stage.stride[axis], stage.padding[axis]
        span = (stage.kernel[axis] - 1) * stage.dilation[axis] + 1
        return _Grid(_ceil(start + pad, step), jump * step,
                     (bias + 2 * pad - span) // step + 1,
                     origin + (span - 1 - 2 * pad) * jump, sampled,
                     phase + window_phase_shift(span, step, pad) * jump)
    if stage.kind == "neighborhood":
        radius = (stage.kernel[axis] // 2) * stage.dilation[axis]
        return _Grid(start + radius, jump, bias, origin, sampled, phase)
    if stage.kind in ("nearest", "bilinear"):
        scale = stage.scale[axis]
        if jump % scale:
            raise ValueError(f"{name}: scale {scale} must divide input spacing {jump}")
        margin = scale // 2 if stage.kind == "bilinear" else 0
        return _Grid(start * scale + margin, jump // scale, bias * scale,
                     origin, sampled or stage.scale != (1, 1), phase)
    if stage.kind == "border":
        before, after = stage.before[axis], stage.after[axis]
        return _Grid(start + before, jump, bias + before + after, origin - 2 * before * jump,
                     sampled, phase - 2 * before * jump)
    if stage.kind not in ("identity", "merge"):
        raise ValueError(f"{name}: unsupported analytical constraint {stage.kind}")
    return source


def _required_stop(stop, stage, axis):
    """Invert the exclusive end of the last retained output window."""
    if stage.kind == "window":
        span = (stage.kernel[axis] - 1) * stage.dilation[axis] + 1
        return (stop - 1) * stage.stride[axis] + span - stage.padding[axis]
    if stage.kind == "neighborhood":
        dilation = stage.dilation[axis]
        kernel = stage.kernel[axis]
        # Shifted edge windows need kernel samples in every residue class.
        # The interior alone can fit one query before the last class is full.
        return max(kernel * dilation, stop + (kernel // 2) * dilation)
    if stage.kind in ("nearest", "bilinear"):
        scale = stage.scale[axis]
        margin = scale // 2 if stage.kind == "bilinear" else 0
        return _ceil(stop + margin, scale)
    if stage.kind == "border":
        return stop - stage.before[axis]
    return stop


def _join(inputs, label):
    """Intersect supporting branches in one common coordinate frame."""
    first = inputs[0]
    for other in inputs[1:]:
        # At legal resampling phases every branch grows by period / stride.
        # Equal signed intercepts therefore prove equal extents for all such tiles.
        if (first.stride != other.stride or first.offset != other.offset or first.phase != other.phase or
                (first.origin != other.origin and not (first.resampled or other.resampled))):
            raise ValueError(f"{label}: incompatible operand spacing, extent or origin")
    return _Grid(max(grid.first for grid in inputs), first.stride, first.offset,
                 first.origin, any(grid.resampled for grid in inputs), first.phase)


def _axis(calls, image, heads, paths, groups, axis):
    grids = {image: _Grid()}
    period = 1
    aligned_edges = False
    for call, rule in calls:
        operands = [grids[key] for key in call.input_ids]
        grid = _join(operands, call.call_id)
        for stage in rule.stages:
            if stage.kind in ("nearest", "bilinear"):
                period = lcm(period, grid.stride)
            grid = _transform(grid, stage, axis, call.call_id)
            if stage.kind == "window":
                period = lcm(period, grid.stride)
            aligned_edges |= grid.resampled
        grids[call.call_id] = grid
    period = lcm(period, *(grids[key].stride for key in heads))
    unit = period if aligned_edges else 1
    # Use one aligned step for each head. A reducer needs all payloads
    # at the same sites. Public predictions keep separate leading borders.
    stops = {}
    for group in groups:
        shared = _join([grids[heads[i]] for i in group], paths[group[0]])
        count = period // shared.stride
        for index in group:
            key = heads[index]
            end = shared.first + count
            if key not in stops or end > stops[key][0]:
                stops[key] = (end, AxisLimit(paths[index], key, shared.first, count, shared.stride, 0))

    for call, rule in reversed(calls):
        stop, owner = stops.get(call.call_id, (0, None))
        grid = grids[call.call_id]
        if stop <= grid.first:
            # Even calls outside the retained outputs must have a valid interior.
            stop = grid.first + 1
            owner = AxisLimit(call.target, call.call_id, grid.first, 1, grid.stride, 0)
        for stage in reversed(rule.stages):
            stop = _required_stop(stop, stage, axis)
        for operand in call.input_ids:
            if operand not in stops or stop > stops[operand][0]:
                stops[operand] = (stop, owner)
    lower, reason = stops[image]
    lower = max(period, lower)
    for call, rule in calls:
        if rule.input_minimum[axis] > lower:
            lower = rule.input_minimum[axis]
            reason = AxisLimit(call.target, call.call_id, 0, 0, 1, lower)
        unit = lcm(unit, rule.input_multiple[axis])
    return _ceil(lower, unit) * unit, period, unit, replace(reason, minimum=lower)


def derive_requirements(calls, image, heads, paths, groups):
    """Resolve each size-independent operator rule once on a bound graph."""
    heads = tuple(heads)
    if not heads or len(heads) != len(paths) or any(not group for group in groups):
        raise ValueError("each output path needs a nonempty payload")
    if tuple(i for group in groups for i in group) != tuple(range(len(heads))):
        raise ValueError("payload groups must partition all heads")
    resolved = []
    for call in calls:
        provider = call.registration.geometry
        describe = getattr(provider, "tile_rule", None)
        rule = describe(call) if callable(describe) else None
        if not isinstance(rule, TileRule):
            raise UnsupportedGeometryError(
                call.target, call.call_id, "missing analytical tile_rule",
                "declare tile_rule(call) with the operator's spatial requirements",
            )
        resolved.append((call, rule))
    dimensions = [_axis(resolved, image, heads, paths, groups, axis) for axis in (0, 1)]
    minimum, alignment, multiple, limits = zip(*dimensions)
    return TileRequirements(minimum, alignment, multiple, limits)
