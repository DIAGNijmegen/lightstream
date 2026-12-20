"""Experimental analytical backward geometry for local spatial FX graphs."""

import math

import torch
from torch import nn

from lightstream.core.engine.tile_cache import CACHE_VERSION
from lightstream.core.geometry import Lost
from .graph import InvalidTileError, _ADD_OPERATORS, _POINTWISE_MODULES
from .rules import pair


_WINDOW_MODULES = (nn.Conv2d, nn.MaxPool2d)


def _dependency_loss(source, output, lost, module):
    """Return the input border outside the retained output dependency envelope."""
    sizes = (source.height, source.width)
    output_sizes = (output.height, output.width)
    borders = ((lost.top, lost.bottom), (lost.left, lost.right))
    stride = pair(module.stride or module.kernel_size)
    padding = pair(module.padding)
    dilation = pair(module.dilation)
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
    """Build a standalone cache for one spatial input and one spatial output.

    The reverse walk supports convolution, max pooling, pointwise modules and
    spatially aligned elementwise addition. Bounds describe possible gradient
    dependencies. Replay owns the head outputs and accumulates their gradients.

    Parameters
    ----------
    trace : GeometryTrace
        FX trace for a single spatial output.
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
    inputs = [node for node in nodes if node.op == "placeholder"]
    if len(inputs) != 1:
        raise ValueError("Backward geometry requires one spatial input")
    output_node = nodes[-1].args[0]
    if not isinstance(output_node, torch.fx.Node):
        raise ValueError("Backward geometry requires one spatial output")
    _, values, graph_output, transforms = trace._evaluate_nodes(height, width, channels)
    output = values[graph_output]
    losses = {output_node: output.lost}
    stats = {}
    alignment = [1, 1]
    for node in reversed(nodes):
        if node not in losses or node.op == "placeholder":
            continue
        lost = losses[node]
        if node.op == "call_function" and node.target in _ADD_OPERATORS:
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
            stride = pair(module.stride or module.kernel_size)
            input_lost = _dependency_loss(source, value, lost, module)
            stats[node.target] = {
                "lost": value.lost,
                "output_shape": (1, value.channels, value.height, value.width),
                "output_stride": torch.tensor([1, *source.stride]),
                "stride": torch.tensor([1, *stride]),
                "grad_lost": lost,
                "backward_valid_lost": input_lost,
            }
            for axis, step in enumerate(value.stride):
                alignment[axis] = math.lcm(alignment[axis], step)
        elif isinstance(module, (*_POINTWISE_MODULES, nn.Linear)):
            input_lost = lost
        else:
            raise ValueError(f"Unsupported backward node {node.name}: {type(module).__name__}")
        _merge_dependency(losses, source_node, input_lost)

    # The replay step must fit within the valid head span after alignment.
    safe_h = (output.height - output.lost.top - output.lost.bottom) * output.stride[0]
    safe_w = (output.width - output.lost.left - output.lost.right) * output.stride[1]
    if safe_h < alignment[0] or safe_w < alignment[1]:
        raise InvalidTileError(
            f"FX node {output_node.name} ({output_node.target}) has no aligned replay step. "
            f"Height: ({output.height} − {int(output.lost.top)} − {int(output.lost.bottom)}) "
            f"× {output.stride[0]} = {safe_h} input pixels, needs at least {alignment[0]}. "
            f"Width: ({output.width} − {int(output.lost.left)} − {int(output.lost.right)}) "
            f"× {output.stride[1]} = {safe_w} input pixels, needs at least {alignment[1]}."
        )
    gradient_lost = Lost(0, 0, max(0, height - safe_h), max(0, width - safe_w))
    shape = torch.Size((1, output.channels, output.height, output.width))
    stride = torch.tensor([1, *output.stride])
    return {
        "engine_cache_version": CACHE_VERSION,
        "analytical_input_dependency_lost": losses[inputs[0]],
        "net_stats": stats,
        "output_stride": stride,
        "output_stride_per_output": [stride],
        "tile_output_shape": shape,
        "tile_output_shapes": [shape],
        "tile_output_lost": output.lost,
        "tile_output_lost_all": [output.lost],
        "tile_gradient_lost": gradient_lost,
        "required_input_alignment": tuple(alignment),
        "output_metadata": [{"path": "output", "stride": output.stride, "shape": tuple(shape)}],
        "output_size_transforms_per_output": [transforms],
        "output_spec": ("tensor", None),
    }


def minimum_square_tile(trace, initial_size, channels=3):
    """Find the smallest aligned square tile with a valid analytical cache.

    Parameters
    ----------
    trace : GeometryTrace
        FX trace for a single spatial output.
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
    shape = minimum_cache["tile_output_shape"]
    stride = minimum_cache["output_stride"]
    lost = minimum_cache["tile_output_lost"]
    report(f"Requested analytical tile: {size}×{size} input pixels")
    report(f"Minimum valid analytical tile: {minimum}×{minimum} input pixels "
           f"(alignment {align_h}×{align_w})")
    report("  Forward bound = (output tile extent − leading loss − trailing loss) × output stride.")
    report("  Subtract the losses to count usable output positions, then convert to input pixels.")
    for axis, side, before, after in ((-2, "H", lost.top, lost.bottom),
                                    (-1, "W", lost.left, lost.right)):
        extent, spacing = int(shape[axis]), int(stride[axis])
        before, after = int(before), int(after)
        report(f"  {side} forward bound at the minimum: "
               f"({extent} − {before} − {after}) × {spacing} "
               f"= {(extent - before - after) * spacing} input pixels")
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


