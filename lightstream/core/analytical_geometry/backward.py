"""Dependency propagation for registry-driven geometry."""

from lightstream.core.geometry import Lost
from .errors import InvalidTileError


def _merge_dependency(losses, node, lost):
    """Keep the bounding envelope of all uses of a node."""
    previous = losses.get(node)
    if previous is not None:
        lost = Lost(
            min(previous.top, lost.top),
            min(previous.left, lost.left),
            min(previous.bottom, lost.bottom),
            min(previous.right, lost.right),
        )
    losses[node] = lost


def propagate_backward(bound_plan, calls):
    """Propagate grouped head envelopes through resolved local providers.

    Parameters
    ----------
    bound_plan : BoundForwardPlan
        Forward geometry already bound to the verified call registrations.
    calls : iterable of ForwardCall
        The same normalized calls used to bind the forward plan.

    Returns
    -------
    tuple
        ``(head_bounds, call_bounds, input_bounds)``. Head bounds are Lost
        borders in internal head order. Call bounds are graph-order tuples of
        ``(call_id, output_lost, ((input_id, input_lost), ...))`` for reached
        calls. Input bounds is ``(image_id, lost)``. These are dependency
        envelopes, not ownership or complete-gradient guarantees. Overlapping
        resampling contributions must be accumulated by replay.
    """
    from .forward import _validate_forward_calls

    calls = tuple(calls)
    _validate_forward_calls(bound_plan.geometry, calls)
    return _propagate_backward_trusted(bound_plan, calls)


def _propagate_backward_trusted(bound_plan, calls):
    """Propagate calls already bound in the current planning transaction."""
    from .model_geometry import _snapshot_grid
    from .operators.base import ForwardGeometry, OperatorContext, SpatialOperand

    geometry = bound_plan.geometry
    image_id, heads = geometry.output_size_transforms[0]
    head_bounds = [Lost(grid.lost.top, grid.lost.left, grid.lost.bottom, grid.lost.right)
                   for grid in geometry.output_grids]
    for group in geometry.reducer_groups:
        common = Lost(*(max(getattr(head_bounds[index], side) for index in group)
                        for side in ("top", "left", "bottom", "right")))
        for index in group:
            grid = geometry.output_grids[index]
            if common.top + common.bottom >= grid.height or common.left + common.right >= grid.width:
                raise InvalidTileError(f"{geometry.output_paths[index]}: reducer group has no valid interior")
            head_bounds[index] = Lost(common.top, common.left, common.bottom, common.right)
    losses = {}
    for head, lost in zip(heads, head_bounds):
        _merge_dependency(losses, head, lost)
    records = []
    for call, entry in reversed(tuple(zip(calls, geometry.calls))):
        if call.call_id not in losses:
            continue
        lost = losses[call.call_id]
        metadata = dict(entry.metadata)
        context = OperatorContext(call.target, call.call_id, call.args, call.kwargs,
                                  tuple(SpatialOperand(name, _snapshot_grid(grid))
                                        for name, grid in zip(call.input_ids, entry.inputs)),
                                  call.configuration)
        forward = ForwardGeometry(_snapshot_grid(entry.output), metadata["size_metadata"],
                                  metadata["alignment"])
        result = call.registration.geometry.backward(
            context, forward, Lost(lost.top, lost.left, lost.bottom, lost.right))
        dependencies = []
        seen = set()
        for dependency in result.dependencies:
            name, border = dependency.binding_id, dependency.lost
            if type(name) is not str or name not in call.input_ids or name in seen:
                raise ValueError(f"{call.call_id}: invalid backward operand {name!r}")
            if type(border) is not Lost or any(type(getattr(border, side)) is not int or
                    getattr(border, side) < 0 for side in ("top", "left", "bottom", "right")):
                raise ValueError(f"{call.call_id}: invalid dependency borders for {name}")
            source = entry.inputs[call.input_ids.index(name)]
            if border.top + border.bottom >= source.height or border.left + border.right >= source.width:
                raise ValueError(f"{call.call_id}: empty dependency envelope for {name}")
            if (max(border.top, source.lost.top) + max(border.bottom, source.lost.bottom) >= source.height
                    or max(border.left, source.lost.left) + max(border.right, source.lost.right) >= source.width):
                raise ValueError(f"{call.call_id}: dependency for {name} misses valid source support")
            seen.add(name)
            snapshot = Lost(border.top, border.left, border.bottom, border.right)
            dependencies.append((name, snapshot))
            _merge_dependency(losses, name, snapshot)
        if seen != set(call.input_ids):
            raise ValueError(f"{call.call_id}: missing backward operand dependencies")
        records.append((call.call_id, Lost(lost.top, lost.left, lost.bottom, lost.right),
                        tuple(dependencies)))
    if image_id not in losses:
        raise ValueError("backward graph has no image dependency")
    return tuple(head_bounds), tuple(reversed(records)), (image_id, losses[image_id])
