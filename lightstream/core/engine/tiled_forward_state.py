"""Per-image state retained between tiled forward and backward."""
from dataclasses import dataclass, field
import torch
from .image_tile_plan import ImageTilePlan


@dataclass
class TiledForwardState:
    image: torch.Tensor | None = None
    plan: ImageTilePlan | None = None
    output_heights: list | None = None
    output_widths: list | None = None
    result_device: torch.device | None = None
    tiles: list = field(default_factory=list)
    reducer_states: dict = field(default_factory=dict)
    active_reducer_mask: torch.Tensor | None = None
    active_reducer_mask_image: torch.Tensor | None = None
    active_source_image: torch.Tensor | None = None
    active_source_image_version: int | None = None
    normalized_reducer_mask: torch.Tensor | None = None
    prepared_reducer_domain_masks: dict = field(default_factory=dict)
    reducer_head_map: dict = field(default_factory=dict)
    reducer_input_indices: dict = field(default_factory=dict)
