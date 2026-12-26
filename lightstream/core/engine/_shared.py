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


def _resize_nearest_bool_mask(mask, output_height, output_width, rows_per_chunk=_MASK_RESIZE_ROWS_PER_CHUNK):
    """Compatibility alias for the assembly mask resizer."""
    from .assembly import _resize_nearest_bool_mask as resize
    return resize(mask, output_height, output_width, rows_per_chunk)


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
