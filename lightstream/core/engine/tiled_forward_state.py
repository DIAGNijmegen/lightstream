"""Per-image state retained between tiled forward and backward."""
from dataclasses import dataclass, field
import torch
from .image_tile_plan import ImageTilePlan


@dataclass
class TiledForwardState:
    """Hold state for the current image until backward replay or release.

    Attributes
    ----------
    image : torch.Tensor or None
        Source image in NCHW layout retained for replay.
    plan : ImageTilePlan or None
        Input-image tile origins and boundary flags for this pass.
    reducer_states : dict
        Per-reducer intermediate state accumulated during forward.
    normalized_reducer_mask : torch.Tensor or None
        Spatial mask selecting the reducer domain for the current image.
    reducer_head_map : dict
        Mapping from flattened output heads to their reducers.
    """
    image: torch.Tensor | None = None
    plan: ImageTilePlan | None = None
    output_heights: list | None = None
    output_widths: list | None = None
    result_device: torch.device | None = None
    tiles: list = field(default_factory=list)
    reducer_states: dict = field(default_factory=dict)
    dense_claimed_boxes: dict = field(default_factory=dict)
    active_reducer_mask: torch.Tensor | None = None
    active_reducer_mask_image: torch.Tensor | None = None
    active_source_image: torch.Tensor | None = None
    active_source_image_version: int | None = None
    normalized_reducer_mask: torch.Tensor | None = None
    prepared_reducer_domain_masks: dict = field(default_factory=dict)
    reducer_head_map: dict = field(default_factory=dict)
    reducer_input_indices: dict = field(default_factory=dict)
