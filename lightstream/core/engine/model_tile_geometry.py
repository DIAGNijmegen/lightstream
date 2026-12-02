"""Measured model geometry, independent of any image run."""
from dataclasses import dataclass, field
from typing import Mapping

import torch
from torch import nn
from lightstream.core.geometry import Lost


@dataclass
class ModelTileGeometry:
    tile_output_shape: torch.Size | None = None
    tile_output_shapes: list[torch.Size] | None = None
    tile_output_lost_all: list[Lost] | None = None
    output_stride_per_output: list[torch.Tensor] | None = None
    output_metadata: tuple[Mapping[str, object], ...] = ()
    required_input_alignment: tuple[int, int] = (1, 1)
    output_size_transforms_per_output: list[list[dict[str, object]]] | None = None
    output_spec: tuple | None = None
    module_stats: dict[nn.Module, dict[str, object]] = field(default_factory=dict)
    base_output_stride: torch.Tensor | None = None
    output_stride: torch.Tensor | None = None
    tile_output_lost: Lost | None = None
    tile_gradient_lost: Lost | None = None
