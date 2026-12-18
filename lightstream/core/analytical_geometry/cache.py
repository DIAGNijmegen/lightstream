"""Adapt experimental forward geometry to a measured engine cache."""

import copy
import math

import torch

from .rules import pair


def apply_forward_geometry(measured_cache, result):
    """Copy measured backward fields and replace the supported forward fields."""
    modules, output, transforms = result
    cache = copy.deepcopy(measured_cache)
    align = [1, 1]
    for name, (source, value, module) in modules.items():
        if name not in cache["net_stats"]:
            continue
        entry = cache["net_stats"][name]
        entry["lost"] = value.lost
        entry["output_shape"] = (1, value.channels, value.height, value.width)
        # Module output_stride is the input grid stride in the existing cache.
        # The head output_stride below uses the grid after the final operator.
        entry["output_stride"] = torch.tensor([1, *source.stride])
        local_stride = pair(getattr(module, "stride", 1) or 1)
        entry["stride"] = torch.tensor([1, *local_stride])
        for axis in range(2):
            align[axis] = math.lcm(align[axis], source.stride[axis] * local_stride[axis])

    shape = torch.Size((1, output.channels, output.height, output.width))
    cache["tile_output_shape"] = shape
    cache["tile_output_shapes"] = [shape]
    cache["tile_output_lost"] = output.lost
    cache["tile_output_lost_all"] = [output.lost]
    cache["output_stride"] = torch.tensor([1, *output.stride])
    cache["output_stride_per_output"] = [cache["output_stride"]]
    cache["required_input_alignment"] = tuple(align)
    cache["output_size_transforms_per_output"] = [transforms]
    cache["output_metadata"] = [
        {"path": "output", "stride": output.stride, "shape": tuple(shape)}
    ]
    return cache
