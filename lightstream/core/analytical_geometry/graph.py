"""Trace once and evaluate forward validity for different tile sizes."""

import operator
from dataclasses import replace
from math import prod

import torch
from torch import nn
from torch.nn import functional as F
from torch.fx import symbolic_trace

from lightstream.core.geometry import Lost
from .rules import Spatial, add_geometry, conv2d_geometry, max_pool2d_geometry, pair


_ADD_OPERATORS = (operator.add, torch.add, operator.iadd)
_MUL_OPERATORS = (operator.mul, torch.mul)
_POINTWISE_MODULES = (nn.ReLU, nn.Identity, nn.BatchNorm2d, nn.GELU, nn.Dropout, nn.LayerNorm)


def _require_nchw(value, node):
    if value.layout != "NCHW":
        raise ValueError(f"{node.name}: expected an NCHW feature grid")


def _channel_norm(source, shape, node):
    """Validate a LayerNorm whose trailing normalized axis is channel only."""
    shape = (shape,) if isinstance(shape, int) else shape
    if source.layout[-1] != "C" or tuple(shape) != (source.channels,):
        raise ValueError(f"{node.name}: LayerNorm must reduce only the channel axis")
    return source


def _constant_reshape(shape, dimensions, node):
    """Infer a static reshape without materializing or reading tensor values."""
    if len(dimensions) == 1 and isinstance(dimensions[0], (tuple, list)):
        dimensions = tuple(dimensions[0])
    if any(type(size) is not int or size < -1 for size in dimensions) or dimensions.count(-1) > 1:
        raise ValueError(f"{node.name}: expected a static tensor reshape")
    known = prod(size for size in dimensions if size != -1)
    if -1 in dimensions and known > 0 and prod(shape) % known == 0:
        return tuple(prod(shape) // known if size == -1 else size for size in dimensions)
    if -1 not in dimensions and known == prod(shape):
        return dimensions
    raise ValueError(f"{node.name}: incompatible static tensor reshape")


def _feature_scale(source, shape, node):
    """Validate a broadcast that cannot select or expand a spatial position."""
    allowed = tuple(source.channels if axis == "C" else 1 for axis in source.layout)
    if len(shape) > len(allowed) or any(
        size not in (1, limit) for size, limit in zip(reversed(shape), reversed(allowed))
    ):
        raise ValueError(f"{node.name}: multiplication requires a scalar or channel-only scale")
    return source


class InvalidTileError(ValueError):
    """Identify the first graph node without a valid spatial interior."""


def trace_geometry(model):
    """Capture a model graph for repeated integer-only geometry evaluations."""
    return GeometryTrace(symbolic_trace(model))


class GeometryTrace:
    """Evaluate supported FX nodes without executing tensor operations."""

    def __init__(self, graph):
        self.graph = graph

    def evaluate(self, height, width, channels=3):
        """Return module geometry, output geometry, and output size transforms."""
        modules, values, output_node, chain = self._evaluate_nodes(height, width, channels)
        return modules, values[output_node], chain

    def _evaluate_nodes(self, height, width, channels):
        """Return the geometry for every call site, including reused pointwise nodes."""
        values = {}
        constants = {}
        modules = {}
        transforms = {}
        for node in self.graph.graph.nodes:
            if node.op == "placeholder":
                value = Spatial(height, width, channels, (1, 1), (0, 0), Lost(0, 0, 0, 0))
                chain = []
            elif node.op == "get_attr":
                tensor = self.graph
                for part in node.target.split("."):
                    tensor = getattr(tensor, part)
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"{node.name}: expected a tensor attribute")
                constants[node] = tuple(tensor.shape)
                continue
            elif node.op == "call_method" and node.target in ("reshape", "view") and node.args[0] in constants:
                constants[node] = _constant_reshape(constants[node.args[0]], node.args[1:], node)
                continue
            elif node.op == "call_module":
                module = self.graph.get_submodule(node.target)
                source = values[node.args[0]]
                chain = transforms[node.args[0]]
                if isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
                    _require_nchw(source, node)
                    rule = conv2d_geometry if isinstance(module, nn.Conv2d) else max_pool2d_geometry
                    value = rule(source, module)
                    chain = [
                        *chain,
                        {
                            "kernel_size": pair(module.kernel_size),
                            "stride": pair(module.stride or module.kernel_size),
                            "padding": pair(module.padding),
                            "dilation": pair(getattr(module, "dilation", 1)),
                        },
                    ]
                elif isinstance(module, nn.Linear):
                    if source.layout[-1] != "C" or source.channels != module.in_features:
                        raise ValueError(f"{node.name}: Linear requires a matching trailing channel axis")
                    value = replace(source, channels=module.out_features)
                elif isinstance(module, _POINTWISE_MODULES):
                    if isinstance(module, nn.BatchNorm2d) and (
                        module.training or not module.track_running_stats
                    ):
                        raise ValueError(
                            f"{node.target}: BatchNorm requires running statistics in eval mode"
                        )
                    if isinstance(module, nn.BatchNorm2d):
                        _require_nchw(source, node)
                    if isinstance(module, nn.Dropout) and module.training:
                        raise ValueError(f"{node.name}: Dropout must be in eval mode")
                    value = (_channel_norm(source, module.normalized_shape, node)
                             if isinstance(module, nn.LayerNorm) else source)
                else:
                    raise ValueError(f"Unsupported FX node {node.name}: {type(module).__name__}")
                if node.target in modules and isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
                    raise ValueError(
                        f"Reused module {node.target} cannot be represented in the current cache"
                    )
                modules[node.target] = (source, value, module)
            elif node.op == "call_function" and node.target in _ADD_OPERATORS:
                value = add_geometry(values[node.args[0]], values[node.args[1]])
                # Both branches share a grid, so either branch describes its output size.
                chain = transforms[node.args[0]]
            elif node.op == "call_function" and node.target is F.gelu:
                source_node = node.args[0] if node.args else node.kwargs["input"]
                value = values[source_node]
                chain = transforms[source_node]
            elif node.op == "call_method" and node.target == "permute":
                source = values[node.args[0]]
                axes = node.args[1:]
                if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
                    axes = axes[0]
                if sorted(axes) != [0, 1, 2, 3]:
                    raise ValueError(f"{node.name}: expected a static 4D axis permutation")
                value = replace(source, layout="".join(source.layout[axis] for axis in axes))
                chain = transforms[node.args[0]]
            elif node.op == "call_function" and node.target is F.layer_norm:
                source_node = node.args[0]
                shape = node.args[1] if len(node.args) > 1 else node.kwargs["normalized_shape"]
                value = _channel_norm(values[source_node], shape, node)
                chain = transforms[source_node]
            elif ((node.op == "call_method" and node.target == "mul")
                  or (node.op == "call_function" and node.target in _MUL_OPERATORS)):
                left, right = node.args[:2]
                source_node, scale = (left, right) if left in values else (right, left)
                shape = () if isinstance(scale, (int, float)) else constants.get(scale)
                if source_node not in values or shape is None:
                    raise ValueError(f"{node.name}: expected one feature grid and one static scale")
                value = _feature_scale(values[source_node], shape, node)
                chain = transforms[source_node]
            elif node.op == "output":
                value = values[node.args[0]]
                _require_nchw(value, node)
                chain = transforms[node.args[0]]
            else:
                raise ValueError(f"Unsupported FX node {node.name}: {node.op} {node.target}")

            if (
                value.height <= 0
                or value.width <= 0
                or value.lost.top + value.lost.bottom >= value.height
                or value.lost.left + value.lost.right >= value.width
            ):
                raise InvalidTileError(
                    f"FX node {node.name} ({node.target}) has no valid interior. "
                    f"Height: {value.height} − {int(value.lost.top)} − {int(value.lost.bottom)} "
                    f"= {value.height - int(value.lost.top) - int(value.lost.bottom)}. "
                    f"Width: {value.width} − {int(value.lost.left)} − {int(value.lost.right)} "
                    f"= {value.width - int(value.lost.left) - int(value.lost.right)}. "
                    "Both valid extents must be at least one feature position."
                )
            values[node] = value
            transforms[node] = chain
        return modules, values, node, chain
