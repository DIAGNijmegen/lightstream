"""Trace once and evaluate forward validity for different tile sizes."""

import operator

import torch
from torch import nn
from torch.fx import symbolic_trace

from lightstream.core.geometry import Lost
from .rules import Spatial, add_geometry, conv2d_geometry, max_pool2d_geometry, pair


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
        values = {}
        modules = {}
        transforms = {}
        for node in self.graph.graph.nodes:
            if node.op == "placeholder":
                value = Spatial(height, width, channels, (1, 1), (0, 0), Lost(0, 0, 0, 0))
                chain = []
            elif node.op == "call_module":
                module = self.graph.get_submodule(node.target)
                source = values[node.args[0]]
                chain = transforms[node.args[0]]
                if isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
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
                elif isinstance(module, (nn.ReLU, nn.Identity, nn.BatchNorm2d)):
                    if isinstance(module, nn.BatchNorm2d) and (
                        module.training or not module.track_running_stats
                    ):
                        raise ValueError(
                            f"{node.target}: BatchNorm requires running statistics in eval mode"
                        )
                    value = source
                else:
                    raise ValueError(f"Unsupported FX node {node.name}: {type(module).__name__}")
                if node.target in modules and isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
                    raise ValueError(
                        f"Reused module {node.target} cannot be represented in the current cache"
                    )
                modules[node.target] = (source, value, module)
            elif node.op == "call_function" and node.target in (operator.add, torch.add, operator.iadd):
                value = add_geometry(values[node.args[0]], values[node.args[1]])
                # Both branches share a grid, so either branch describes its output size.
                chain = transforms[node.args[0]]
            elif node.op == "output":
                value = values[node.args[0]]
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
                    f"{node.name}: shape=({value.height}, {value.width}) {value.lost}"
                )
            values[node] = value
            transforms[node] = chain
        return modules, value, chain
