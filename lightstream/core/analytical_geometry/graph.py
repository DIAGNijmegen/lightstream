"""Trace once and evaluate forward validity for different tile sizes."""

import operator
from dataclasses import replace
from math import prod

import torch
from torch import nn
from torch.nn import functional as F
from torch.fx import GraphModule, Node, Tracer

from lightstream.core.geometry import Lost
from lightstream.core.layers import ChannelLayerNorm, NeighborhoodAttention2D, StreamingMerge
from lightstream.core.engine.output_helpers import _flatten_output_structure
from lightstream.core.reducers import AdditiveReducer
from .rules import (Spatial, avg_pool2d_geometry, bilinear_geometry, bilinear_scale, conv2d_geometry,
                    max_pool2d_geometry, merge_geometry, neighborhood_attention_geometry, pair)


_ADD_OPERATORS = (operator.add, torch.add, operator.iadd)
_MUL_OPERATORS = (operator.mul, torch.mul)
_POINTWISE_FUNCTIONS = (F.gelu, torch.sigmoid, torch.logit)
_POINTWISE_METHODS = ("sigmoid", "logit")
_POINTWISE_MODULES = (
    nn.ReLU, nn.Identity, nn.BatchNorm2d, nn.GELU, nn.Dropout, nn.LayerNorm, nn.Sigmoid, ChannelLayerNorm,
)
_WINDOW_RULES = {nn.Conv2d: conv2d_geometry, nn.MaxPool2d: max_pool2d_geometry,
                 nn.AvgPool2d: avg_pool2d_geometry}
_LOCAL_WINDOWS = tuple(_WINDOW_RULES)
_WINDOW_MODULES = (*_LOCAL_WINDOWS, NeighborhoodAttention2D, nn.Upsample)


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


class UnalignedUpsampleTile(InvalidTileError):
    """Report a tile size that changes the sampling phase at an image edge."""

    def __init__(self, node, height, width, alignment):
        self.alignment = alignment
        super().__init__(
            f"FX node {node.name} ({node.target}) requires input tile {height}×{width} "
            f"to align to its pre-upsample stride {alignment[0]}×{alignment[1]}"
        )


class _GeometryTracer(Tracer):
    """Keep spatial module contracts visible in FX."""

    def is_leaf_module(self, module, module_qualified_name):
        if isinstance(module, (NeighborhoodAttention2D, ChannelLayerNorm, StreamingMerge, AdditiveReducer)):
            return True
        return super().is_leaf_module(module, module_qualified_name)


def _is_addition(graph, node):
    if node.op == "call_function":
        return node.target in _ADD_OPERATORS
    if node.op == "call_module":
        module = graph.get_submodule(node.target)
        return isinstance(module, StreamingMerge) and module.mode == "add"
    return False


def _is_multiplication(graph, node):
    if node.op == "call_function":
        return node.target in _MUL_OPERATORS
    if node.op == "call_method":
        return node.target == "mul"
    if node.op == "call_module":
        module = graph.get_submodule(node.target)
        return isinstance(module, StreamingMerge) and module.mode == "multiply"
    return False


def _is_spatial_merge(graph, node, values):
    return (
        (_is_addition(graph, node) or _is_multiplication(graph, node))
        and len(node.args) == 2 and all(arg in values for arg in node.args)
    )


def trace_geometry(model):
    """Capture a model graph for repeated integer-only geometry evaluations."""
    tracer = _GeometryTracer()
    return GeometryTrace(GraphModule(model, tracer.trace(model)))


class GeometryTrace:
    """Evaluate supported FX nodes without executing tensor operations."""

    def __init__(self, graph):
        self.graph = graph
        output = next(node for node in graph.graph.nodes if node.op == "output")
        public_outputs, self.output_spec, paths = _flatten_output_structure(
            output.args[0], include_paths=True, leaf_type=Node
        )
        self.reducers = {
            node for node in graph.graph.nodes if node.op == "call_module"
            and isinstance(graph.get_submodule(node.target), AdditiveReducer)
        }
        inputs = [node for node in graph.graph.nodes if node.op == "placeholder" and node.target != "mask"]
        if len(inputs) != 1:
            raise ValueError("Analytical geometry requires one spatial image input")
        self.input = inputs[0]
        self.heads = []
        self.paths = []
        self.head_groups = []
        for node, path in zip(public_outputs, paths):
            payload = node.args if node in self.reducers else (node,)
            if not payload or any(not isinstance(operand, Node) for operand in payload):
                raise ValueError(f"{path}: expected spatial tensor inputs")
            self.head_groups.append(range(len(self.heads), len(self.heads) + len(payload)))
            self.heads.extend(payload)
            self.paths.extend(
                [path] if len(payload) == 1 else [f"{path}[{index}]" for index in range(len(payload))]
            )
        if not self.heads:
            raise ValueError("Analytical geometry requires at least one output tensor")
        for node in self.reducers:
            if public_outputs.count(node) != 1 or any(user is not output for user in node.users):
                raise ValueError(f"{node.name}: analytical reducers must be distinct terminal outputs")
            mask = node.kwargs.get("mask")
            if mask is not None and (not isinstance(mask, Node) or mask.op != "placeholder" or mask.target != "mask"):
                raise ValueError(f"{node.name}: pass the reducer mask via the model's mask input")
        if len({node.target for node in self.reducers}) != len(self.reducers):
            raise ValueError("Each analytical reducer instance must belong to one public output")

    def evaluate(self, height, width, channels=3):
        """Return module geometry, output geometry, and output size transforms."""
        modules, values, transforms = self._evaluate_nodes(height, width, channels)
        outputs = tuple(values[node] for node in self.heads)
        chains = tuple(transforms[node] for node in self.heads)
        if self.output_spec[0] == "tensor" and len(outputs) == 1:
            return modules, outputs[0], chains[0]
        return modules, outputs, chains

    def _evaluate_nodes(self, height, width, channels):
        """Return the geometry for every call site, including reused pointwise nodes."""
        values = {}
        constants = {}
        modules = {}
        transforms = {}
        for node in self.graph.graph.nodes:
            if node.op == "placeholder":
                if node is not self.input:
                    if any(user not in self.reducers or user.kwargs.get("mask") is not node
                           for user in node.users):
                        raise ValueError(f"{node.name}: masks are supported only at terminal reducers")
                    continue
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
            elif node.op == "call_function" and node.target is operator.getitem and node.args[0] in constants:
                shape = constants[node.args[0]]
                index = node.args[1]
                if type(index) is not int or not shape or not -shape[0] <= index < shape[0]:
                    raise ValueError(f"{node.name}: expected a valid static integer index")
                constants[node] = shape[1:]
                continue
            elif _is_spatial_merge(self.graph, node, values):
                value = merge_geometry(values[node.args[0]], values[node.args[1]])
                # Both branches share a grid, so either branch describes its output size.
                chain = transforms[node.args[0]]
            elif _is_addition(self.graph, node):
                left, right = node.args[:2]
                source, scalar = (left, right) if left in values else (right, left)
                if type(scalar) is not int or scalar != 0 or source not in values:
                    raise ValueError(f"{node.name}: addition requires two spatial grids or a zero summation seed")
                value, chain = values[source], transforms[source]
            elif node.op == "call_module":
                module = self.graph.get_submodule(node.target)
                if node in self.reducers:
                    source = values[node.args[0]]
                    _require_nchw(source, node)
                    for operand in node.args[1:]:
                        other = values[operand]
                        aligned = (other.height, other.width, other.stride, other.layout) == (
                            source.height, source.width, source.stride, source.layout
                        )
                        if not aligned or (other.origin != source.origin and not (other.resampled or source.resampled)):
                            raise ValueError(f"{node.name}: reducer inputs must share an NCHW grid")
                    continue
                source = values[node.args[0]]
                chain = transforms[node.args[0]]
                if isinstance(module, _LOCAL_WINDOWS):
                    _require_nchw(source, node)
                    rule = next(rule for kind, rule in _WINDOW_RULES.items() if isinstance(module, kind))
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
                elif isinstance(module, NeighborhoodAttention2D):
                    _require_nchw(source, node)
                    if pair(module.dilation) != (1, 1):
                        raise ValueError(f"{node.name}: analytical neighborhood attention requires dilation 1")
                    value = neighborhood_attention_geometry(source, module.kernel_size)
                elif isinstance(module, nn.Upsample):
                    _require_nchw(source, node)
                    scale = bilinear_scale(source, module)
                    if height % source.stride[0] or width % source.stride[1]:
                        raise UnalignedUpsampleTile(node, height, width, source.stride)
                    value = bilinear_geometry(source, scale)
                    chain = [*chain, {"scale_factor": scale}]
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
                    if isinstance(module, (nn.BatchNorm2d, ChannelLayerNorm)):
                        _require_nchw(source, node)
                    if isinstance(module, ChannelLayerNorm) and module.num_channels != source.channels:
                        raise ValueError(f"{node.name}: ChannelLayerNorm requires matching channels")
                    if isinstance(module, nn.Dropout) and module.training:
                        raise ValueError(f"{node.name}: Dropout must be in eval mode")
                    value = (_channel_norm(source, module.normalized_shape, node)
                             if isinstance(module, nn.LayerNorm) else source)
                else:
                    raise ValueError(f"Unsupported FX node {node.name}: {type(module).__name__}")
                if node.target in modules and isinstance(module, _WINDOW_MODULES):
                    raise ValueError(
                        f"Reused module {node.target} cannot be represented in the current cache"
                    )
                modules[node.target] = (source, value, module)
            elif ((node.op == "call_function" and node.target in _POINTWISE_FUNCTIONS)
                  or (node.op == "call_method" and node.target in _POINTWISE_METHODS)):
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
            elif _is_multiplication(self.graph, node):
                left, right = node.args[:2]
                source_node, scale = (left, right) if left in values else (right, left)
                shape = () if isinstance(scale, (int, float)) else constants.get(scale)
                if source_node not in values or shape is None:
                    raise ValueError(f"{node.name}: expected one feature grid and one static scale")
                value = _feature_scale(values[source_node], shape, node)
                chain = transforms[source_node]
            elif node.op == "output":
                for head in self.heads:
                    _require_nchw(values[head], head)
                break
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
        return modules, values, transforms
