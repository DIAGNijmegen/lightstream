"""Experimental analytical backward geometry for sequential CNNs."""

import math

import torch
from torch import nn

from lightstream.core.engine.tile_cache import CACHE_VERSION
from lightstream.core.geometry import Lost
from .rules import pair


def _dependency_loss(source, output, lost, module):
    """Return the input border outside the retained output dependency envelope."""
    sizes = (source.height, source.width)
    output_sizes = (output.height, output.width)
    borders = ((lost.top, lost.bottom), (lost.left, lost.right))
    stride = pair(module.stride)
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
    modules, output, transforms = trace.evaluate(height, width, channels)
    graph_nodes = list(trace.graph.graph.nodes)
    previous = None
    ordered = []
    for node in graph_nodes:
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
            ordered.append((node.target, module))
        elif node.op == "output":
            if node.args[0] is not previous:
                raise ValueError("Backward prototype requires one linear output")
        else:
            raise ValueError(f"Unsupported backward node {node.name}: {node.op}")
        previous = node

    stats = {}
    loss = output.lost
    alignment = [1, 1]
    for name, module in reversed(ordered):
        source, value, _ = modules[name]
        if isinstance(module, nn.Conv2d):
            stats[name] = {
                "lost": value.lost,
                "output_shape": (1, value.channels, value.height, value.width),
                "output_stride": torch.tensor([1, *source.stride]),
                "stride": torch.tensor([1, *pair(module.stride)]),
                "grad_lost": loss,
            }
            for axis, stride in enumerate(pair(module.stride)):
                alignment[axis] = math.lcm(alignment[axis], source.stride[axis] * stride)
            loss = _dependency_loss(source, value, loss, module)
            stats[name]["backward_valid_lost"] = loss

    # The replay step must fit within the valid head span after alignment.
    safe_h = (output.height - output.lost.top - output.lost.bottom) * output.stride[0]
    safe_w = (output.width - output.lost.left - output.lost.right) * output.stride[1]
    if safe_h < alignment[0] or safe_w < alignment[1]:
        raise ValueError("Tile has no aligned replay step")
    gradient_lost = Lost(0, 0, max(0, height - safe_h), max(0, width - safe_w))
    shape = torch.Size((1, output.channels, output.height, output.width))
    stride = torch.tensor([1, *output.stride])
    return {
        "engine_cache_version": CACHE_VERSION,
        "analytical_input_dependency_lost": loss,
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


