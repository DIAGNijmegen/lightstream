"""
Author: Hans Pinckaers
MIT License
"""
import math
import copy
import logging
from dataclasses import dataclass
from types import MappingProxyType
from typing import List

import numpy as np
import torch
import torch.autograd
import torch.backends
import torch.nn.functional

from lightstream.core.geometry import (
    Sides,
    Box,
    Lost,
    _ntuple,
    _new_value_indices,
    B_DIM,
    C_DIM,
    H_DIM,
    W_DIM,
)
from lightstream.core.layers.conv import StreamingConv2d
from lightstream.core.layers.upsample import StreamingUpsample2d
from lightstream.core.layers.layer_norm import (
    ChannelLayerNorm,
    StreamingChannelLayerNorm,
)
from lightstream.core.layers.layer_scale import LayerScale, StreamingLayerScale
from lightstream.core.layers.statisticsprobe import StatisticsProbe
from lightstream.core.layers.merge import StreamingMerge
from lightstream.core.layers.neighborhood_attention import (
    NeighborhoodAttention2D,
    StreamingNeighborhoodAttention2D,
)


logger = logging.getLogger(__name__)

# Keep each temporary indexing result reasonably small while still amortizing
# the cost of launching an indexing operation (especially on accelerators).
_MASK_RESIZE_ROWS_PER_CHUNK = 4096

_triple = _ntuple(3)


BACKWARD_STREAMING_MODULE_TYPES = (
    StreamingConv2d,
    StreamingUpsample2d,
    StreamingChannelLayerNorm,
    StreamingLayerScale,
    StreamingNeighborhoodAttention2D,
)


def _resize_nearest_bool_mask(
    mask: torch.Tensor,
    output_height: int,
    output_width: int,
    rows_per_chunk: int = _MASK_RESIZE_ROWS_PER_CHUNK,
) -> torch.Tensor:
    """Resize a normalized 2D bool mask using PyTorch's legacy nearest mapping.

    ``interpolate(mode="nearest")`` selects source coordinate
    ``floor(target_coordinate * source_size / target_size)``.  Coordinates are
    always calculated in the complete output domain; chunking only limits the
    number of output rows materialized by each advanced-indexing operation.
    """
    if mask.ndim < 2 or mask.dtype != torch.bool:
        raise ValueError("mask must be a boolean tensor with spatial dimensions")
    output_height, output_width = int(output_height), int(output_width)
    rows_per_chunk = int(rows_per_chunk)
    if output_height <= 0 or output_width <= 0:
        raise ValueError("output_height and output_width must be positive")
    if rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be positive")

    source_height, source_width = mask.shape[-2:]
    if source_height == 0 or source_width == 0:
        raise ValueError("source mask dimensions must be positive")
    if (source_height, source_width) == (output_height, output_width):
        return mask

    # Integer arithmetic is both exact and identical to interpolate's legacy
    # nearest-neighbour coordinate transformation (not ``nearest-exact``).
    target_columns = torch.arange(output_width, device=mask.device)
    source_columns = torch.div(target_columns * source_width, output_width, rounding_mode="floor")
    resized = torch.empty((*mask.shape[:-2], output_height, output_width), dtype=torch.bool, device=mask.device)
    for start in range(0, output_height, rows_per_chunk):
        end = min(start + rows_per_chunk, output_height)
        target_rows = torch.arange(start, end, device=mask.device)
        source_rows = torch.div(target_rows * source_height, output_height, rounding_mode="floor")
        resized[..., start:end, :] = mask[..., source_rows[:, None], source_columns[None, :]]
    return resized


def _is_spatial_preserving_pointwise_module(module):
    """Return True for pointwise channel modules that preserve spatial support."""
    return isinstance(
        module,
        (
            ChannelLayerNorm,
            StreamingChannelLayerNorm,
            LayerScale,
            StreamingLayerScale,
            StatisticsProbe,
            StreamingMerge,
        ),
    )


def _is_backward_streaming_module(module):
    """Return True for streaming modules that need backward tile location state."""
    return isinstance(module, BACKWARD_STREAMING_MODULE_TYPES)


@dataclass(frozen=True)
class ForwardContext:
    """Hold the coordinates and state needed to execute a forward tile.
    """
    image: torch.Tensor
    tile_height: int
    tile_width: int
    output_heights: list
    output_widths: list
    valid_input_height: int
    valid_input_width: int
    n_rows: int
    n_cols: int
    result_device: torch.device


@dataclass(frozen=True)
class BackwardContext:
    """Hold image and output geometry for backward tile replay.

    Attributes
    ----------
    image : torch.Tensor
        Source image in NCHW layout.
    grad_tensors : list
        Flattened internal head gradients; auxiliary heads may contain None.
    tile_height, tile_width : int
        Input tile dimensions in pixels.
    output_heights, output_widths : list of int
        Full spatial dimensions for each output head.
    """
    image: torch.Tensor
    grad_tensors: list
    tile_height: int
    tile_width: int
    output_heights: list
    output_widths: list


