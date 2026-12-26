"""Experimental analytical backward geometry for local spatial FX graphs."""

import math

import torch
from torch import nn

from lightstream.core.legacy_tile_schema import LEGACY_TILE_CACHE_VERSION as CACHE_VERSION
from lightstream.core.geometry import Lost
from lightstream.core.layers import NeighborhoodAttention2D
from .graph import InvalidTileError, UnalignedUpsampleTile, _is_spatial_merge, _POINTWISE_MODULES, _WINDOW_MODULES
from .rules import bilinear_dependency_loss, neighborhood_attention_dependency_loss, pair


def _dependency_loss(source, output, lost, module):
    """Return the input border outside the retained output dependency envelope."""
    sizes = (source.height, source.width)
    output_sizes = (output.height, output.width)
    borders = ((lost.top, lost.bottom), (lost.left, lost.right))
    stride = pair(module.stride or module.kernel_size)
    padding = pair(module.padding)
    dilation = pair(getattr(module, "dilation", 1))
    kernel = pair(module.kernel_size)
    result = []
    for axis in range(2):
        effective = dilation[axis] * (kernel[axis] - 1) + 1
        start = max(0, borders[axis][0] * stride[axis] - padding[axis])
        stop = min(
            sizes[axis],
            (output_sizes[axis] - borders[axis][1] - 1) * stride[axis]
            - padding[axis] + effective,
        )
        result.append((start, sizes[axis] - stop))
    return Lost(result[0][0], result[1][0], result[0][1], result[1][1])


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


def sequential_cache(trace, height, width, channels=3):
    """Create a standalone cache for a sequential convolutional model.

    Parameters
    ----------
    trace : GeometryTrace
        FX trace containing a linear chain of Conv2d, ReLU, and Identity nodes.
    height, width : int
        Input tile dimensions.
    channels : int, optional
        Input channel count.

    Returns
    -------
    dict
        Engine-compatible forward geometry and analytical backward dependency
        envelopes. Gradient contributions are accumulated by the replay engine.
    """
    previous = None
    for node in trace.graph.graph.nodes:
        if node.op == "placeholder":
            if previous is not None:
                raise ValueError("Only one input is supported")
        elif node.op == "call_module":
            module = trace.graph.get_submodule(node.target)
            if not isinstance(module, (nn.Conv2d, nn.ReLU, nn.Identity)):
                raise ValueError(f"Unsupported backward node {node.name}: {type(module).__name__}")
            if node.args[0] is not previous:
                raise ValueError(f"Backward prototype requires a linear graph: {node.name}")
            if isinstance(module, nn.Conv2d) and any(s not in (1, 2) for s in pair(module.stride)):
                raise ValueError(f"Unsupported convolution stride at {node.name}")
        elif node.op == "output":
            if node.args[0] is not previous:
                raise ValueError("Backward prototype requires one linear output")
        else:
            raise ValueError(f"Unsupported backward node {node.name}: {node.op}")
        previous = node
    return graph_cache(trace, height, width, channels)


def graph_cache(trace, height, width, channels=3, *, report=print):
    """Build a standalone cache for one image and structured spatial heads.

    The reverse walk supports convolution, pooling, neighborhood attention,
    pointwise modules and spatially aligned elementwise merges. Bounds
    describe possible gradient dependencies. Replay owns the head outputs and
    accumulates their gradients.

    Parameters
    ----------
    trace : GeometryTrace
        FX trace with spatial outputs or terminal additive reducers.
    height, width : int
        Requested input tile dimensions.
    channels : int, optional
        Input channel count.
    report : callable or None, optional
        For square tiles, receive each line of the minimum-size diagnostic.
        Defaults to `print`. The report includes the forward bound at the
        minimum and the reason the next smaller aligned size fails, if
        there is one. Pass None to skip the search. Rectangular tiles skip
        the search and report.

    Returns
    -------
    dict
        Engine-compatible forward and backward geometry for the requested tile.

    Raises
    ------
    InvalidTileError
        If the requested tile has no valid interior or aligned replay step.
        With reporting enabled, the error also includes the minimum size.
    """
    if report is not None and height == width:
        return _reported_square_cache(trace, height, channels, report)

    nodes = list(trace.graph.graph.nodes)
    _, values, transforms = trace._evaluate_nodes(height, width, channels)
    outputs = [values[node] for node in trace.heads]
    head_losses = [output.lost for output in outputs]
    for group in trace.head_groups:
        if len(group) > 1:
            common = Lost(*(max(getattr(head_losses[index], side) for index in group)
                            for side in ("top", "left", "bottom", "right")))
            for index in group:
                head_losses[index] = common
    losses = {}
    for node, lost in zip(trace.heads, head_losses):
        _merge_dependency(losses, node, lost)
    stats = {}
    alignment = [1, 1]
    uses_upsampling = False
    for node in reversed(nodes):
        if node not in losses or node.op == "placeholder":
            continue
        lost = losses[node]
        if _is_spatial_merge(trace.graph, node, values):
            for operand in node.args[:2]:
                _merge_dependency(losses, operand, lost)
            continue
        if node.op in ("call_function", "call_method"):
            # Forward rules validate these as spatially local. Tensor attributes
            # and their reshapes have no feature grid to propagate loss through.
            spatial_inputs = [operand for operand in node.all_input_nodes if operand in values]
            if len(spatial_inputs) != 1:
                raise ValueError(f"Expected one spatial input for {node.name}")
            _merge_dependency(losses, spatial_inputs[0], lost)
            continue
        if node.op != "call_module":
            raise ValueError(f"Unsupported backward node {node.name}: {node.op}")
        module = trace.graph.get_submodule(node.target)
        source_node = node.args[0]
        if isinstance(module, _WINDOW_MODULES):
            source, value = values[source_node], values[node]
            is_upsample = isinstance(module, nn.Upsample)
            stride = (1, 1) if is_upsample else pair(module.stride or module.kernel_size)
            entry = {
                "lost": value.lost,
                "output_shape": (1, value.channels, value.height, value.width),
                "output_stride": torch.tensor([1, *(value.stride if is_upsample else source.stride)]),
                "stride": torch.tensor([1, *stride]),
                "grad_lost": lost,
            }
            if isinstance(module, NeighborhoodAttention2D):
                input_lost = neighborhood_attention_dependency_loss(source, lost, module.kernel_size)
                entry["directional_spatial_support"] = module.directional_spatial_support
            elif is_upsample:
                uses_upsampling = True
                scale = transforms[node][-1]["scale_factor"]
                input_lost = bilinear_dependency_loss(source, lost, scale)
                entry.update(
                    scale_factor_hw=scale,
                    pre_upsample_output_stride=torch.tensor([1, *source.stride]),
                    post_upsample_output_stride=entry["output_stride"],
                    upsample_forward_output_lost=value.lost,
                )
                # Bilinear replay accumulates partial input contributions.
                # Its dependency envelope is not a completeness constraint.
                for axis, step in enumerate(source.stride):
                    alignment[axis] = math.lcm(alignment[axis], step)
            else:
                input_lost = _dependency_loss(source, value, lost, module)
            entry["backward_valid_lost"] = input_lost
            stats[node.target] = entry
            for axis, step in enumerate(value.stride):
                alignment[axis] = math.lcm(alignment[axis], step)
        elif isinstance(module, (*_POINTWISE_MODULES, nn.Linear)):
            input_lost = lost
        else:
            raise ValueError(f"Unsupported backward node {node.name}: {type(module).__name__}")
        _merge_dependency(losses, source_node, input_lost)

    if uses_upsampling and (height % alignment[0] or width % alignment[1]):
        raise UnalignedUpsampleTile(trace.heads[0], height, width, tuple(alignment))
    bounds = []
    for node, output, lost in zip(trace.heads, outputs, head_losses):
        safe_h = (output.height - lost.top - lost.bottom) * output.stride[0]
        safe_w = (output.width - lost.left - lost.right) * output.stride[1]
        if safe_h < alignment[0] or safe_w < alignment[1]:
            raise InvalidTileError(
                f"FX node {node.name} ({node.target}) has no aligned replay step. "
                f"Height: ({output.height} − {int(lost.top)} − {int(lost.bottom)}) "
                f"× {output.stride[0]} = {safe_h} input pixels, needs at least {alignment[0]}. "
                f"Width: ({output.width} − {int(lost.left)} − {int(lost.right)}) "
                f"× {output.stride[1]} = {safe_w} input pixels, needs at least {alignment[1]}."
            )
        bounds.append((safe_h, safe_w))
    safe_h, safe_w = map(min, zip(*bounds))
    gradient_lost = Lost(0, 0, max(0, height - safe_h), max(0, width - safe_w))
    shapes = [torch.Size((1, output.channels, output.height, output.width)) for output in outputs]
    strides = [torch.tensor([1, *output.stride]) for output in outputs]
    return {
        "engine_cache_version": CACHE_VERSION,
        "analytical_input_dependency_lost": losses[trace.input],
        "net_stats": stats,
        "output_stride": strides[0],
        "output_stride_per_output": strides,
        "tile_output_shape": shapes[0],
        "tile_output_shapes": shapes,
        "tile_output_lost": head_losses[0],
        "tile_output_lost_all": head_losses,
        "tile_gradient_lost": gradient_lost,
        "required_input_alignment": tuple(alignment),
        **({"requires_aligned_input": True} if uses_upsampling else {}),
        "output_metadata": [{"path": path, "stride": output.stride, "shape": tuple(shape)}
                            for path, output, shape in zip(trace.paths, outputs, shapes)],
        "output_size_transforms_per_output": [transforms[node] for node in trace.heads],
        "output_spec": trace.output_spec,
    }


def minimum_square_tile(trace, initial_size, channels=3):
    """Find the smallest aligned square tile with a valid analytical cache.

    Parameters
    ----------
    trace : GeometryTrace
        FX trace with spatial outputs or terminal additive reducers.
    initial_size : int
        Positive square tile size used to start the search for a valid bound.
    channels : int, optional
        Input channel count.

    Returns
    -------
    tuple
        The minimum size, its cache, and the error message for the previous
        aligned size, or None when the minimum is the first aligned size.

    Notes
    -----
    Only integer geometry is evaluated. An exhaustive scan of aligned
    candidates below a known valid size avoids assuming validity is monotonic.
    Unsupported graph operations propagate their original errors.
    """
    if initial_size < 1:
        raise ValueError("initial tile size must be positive")
    upper = initial_size
    while True:
        try:
            upper_cache = graph_cache(trace, upper, upper, channels, report=None)
        except UnalignedUpsampleTile as exc:
            multiple = math.lcm(*exc.alignment)
            upper = ((upper + multiple - 1) // multiple) * multiple
            continue
        except InvalidTileError:
            upper *= 2
            continue
        alignment = math.lcm(*upper_cache["required_input_alignment"])
        if upper % alignment == 0:
            break
        upper = ((upper + alignment - 1) // alignment) * alignment

    blocked = None
    for size in range(alignment, upper, alignment):
        try:
            return size, graph_cache(trace, size, size, channels, report=None), blocked
        except InvalidTileError as exc:
            blocked = str(exc)
    return upper, upper_cache, blocked


def _reported_square_cache(trace, size, channels, report):
    """Report the minimum aligned square tile and validate the requested size."""
    minimum, minimum_cache, blocker = minimum_square_tile(trace, size, channels)
    align_h, align_w = minimum_cache["required_input_alignment"]
    report(f"Requested analytical tile: {size}×{size} input pixels")
    report(f"Minimum valid analytical tile: {minimum}×{minimum} input pixels "
           f"(alignment {align_h}×{align_w})")
    report("  Forward bound = (output tile extent − leading loss − trailing loss) × output stride.")
    report("  Subtract the losses to count usable output positions, then convert to input pixels.")
    multiple_heads = len(minimum_cache["tile_output_shapes"]) > 1
    for metadata, shape, stride, lost in zip(
        minimum_cache["output_metadata"], minimum_cache["tile_output_shapes"],
        minimum_cache["output_stride_per_output"], minimum_cache["tile_output_lost_all"],
    ):
        prefix = f"Head {metadata['path']} " if multiple_heads else ""
        for axis, side, before, after in ((-2, "H", lost.top, lost.bottom),
                                         (-1, "W", lost.left, lost.right)):
            extent, spacing = int(shape[axis]), int(stride[axis])
            before, after = int(before), int(after)
            report(f"  {prefix}{side} forward bound at the minimum: "
                   f"({extent} − {before} − {after}) × {spacing} = "
                   f"{(extent - before - after) * spacing} input pixels")
    if blocker is not None:
        previous = minimum - math.lcm(align_h, align_w)
        report(f"  At {previous}×{previous}, the next smaller aligned tile: {blocker}")

    if size == minimum:
        return minimum_cache
    try:
        requested_cache = graph_cache(trace, size, size, channels, report=None)
    except InvalidTileError as exc:
        raise InvalidTileError(
            f"Requested analytical tile {size}×{size} is invalid "
            f"(minimum aligned square tile {minimum}×{minimum}). {exc}"
        ) from None
    if size < minimum:
        raise InvalidTileError(
            f"Requested analytical tile {size}×{size} is below "
            f"the minimum aligned square tile {minimum}×{minimum}."
        )
    return requested_cache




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
    from .forward import bind_forward_plan
    from .model_geometry import _snapshot_grid
    from .operators.base import ForwardGeometry, OperatorContext, SpatialOperand

    calls = tuple(calls)
    geometry = bound_plan.geometry
    bind_forward_plan(geometry, calls)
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
