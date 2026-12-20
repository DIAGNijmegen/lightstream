"""Measured model geometry, independent of any image run."""
from dataclasses import dataclass, field
from typing import Mapping

import torch
from torch import nn
from lightstream.core.geometry import Lost


@dataclass
class ModelTileGeometry:
    """Store measurements reused across images and cache reloads.

    Attributes
    ----------
    module_stats : dict
        Maps module instances to measured support, stride and loss metadata.
    tile_output_shapes, tile_output_lost_all : list
        Shape and invalid border widths for each flattened output head.
    output_stride_per_output : list of torch.Tensor
        Input-relative stride vectors for the corresponding output heads.
    required_input_alignment : tuple of int
        Required vertical and horizontal tile-origin alignment in input pixels.
    output_spec : tuple
        Structure used to reconstruct the model's public outputs.
    """
    tile_output_shape: torch.Size | None = None
    tile_output_shapes: list[torch.Size] | None = None
    tile_output_lost_all: list[Lost] | None = None
    output_stride_per_output: list[torch.Tensor] | None = None
    output_metadata: tuple[Mapping[str, object], ...] = ()
    required_input_alignment: tuple[int, int] = (1, 1)
    requires_aligned_input: bool = False
    output_size_transforms_per_output: list[list[dict[str, object]]] | None = None
    output_spec: tuple | None = None
    module_stats: dict[nn.Module, dict[str, object]] = field(default_factory=dict)
    base_output_stride: torch.Tensor | None = None
    output_stride: torch.Tensor | None = None
    tile_output_lost: Lost | None = None
    tile_gradient_lost: Lost | None = None
