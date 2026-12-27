"""Own the lifetime of one recorded forward without retaining output tiles."""

from contextlib import ExitStack
from dataclasses import dataclass, field

import torch

from lightstream.core.geometry import Box

from .lifecycle import LifecycleBindings, TileContext
from .planning import ImageTilePlan


def validate_image_shape(shape, expected_channels=None):
    """Require a nonempty NCHW image before touching an existing run."""
    if len(shape) != 4 or any(size <= 0 for size in shape):
        raise ValueError(f"Expected a nonempty NCHW image, received shape {tuple(shape)}")
    if expected_channels is not None and shape[1] != expected_channels:
        raise ValueError(f"Expected {expected_channels} image channels, received {shape[1]}")


def tensor_version(tensor):
    """Inference tensors have no version counter even outside inference mode."""
    if tensor is None or tensor.is_inference():
        return None
    return tensor._version


@dataclass
class ForwardState:
    """Own a single image scope until release or the end of replay.

    Tile origins use input pixels. The plan describes the grid, while tiles
    records exactly the order used, including shifted final origins. Callback
    contexts never hold the source, masks, outputs or reducer statistics.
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
    phase: str = "idle"
    source_shape: tuple | None = None
    mask_version: int | None = None
    bindings: LifecycleBindings | None = None
    cleanup: ExitStack = field(default_factory=ExitStack)
    repeat_key: tuple | None = None
    replay_index: int = 0
    public_shapes: tuple = ()

    def close(self, error=None):
        """Close all participants and release even externally observed state."""
        self.phase = "closing"
        try:
            if error is None:
                self.cleanup.close()
            else:
                self.cleanup.__exit__(type(error), error, error.__traceback__)
        except BaseException as cleanup_error:
            if error is None:
                raise
            LifecycleBindings._note_cleanup(error, cleanup_error)
        finally:
            # Release payloads in place so observers of the previous state
            # cannot retain image data through the engine's compatibility view.
            self.image = self.active_source_image = self.active_reducer_mask_image = None
            self.active_reducer_mask = self.normalized_reducer_mask = None
            self.prepared_reducer_domain_masks.clear()
            self.dense_claimed_boxes.clear()
            self.reducer_states.clear()
            self.reducer_head_map.clear()
            self.reducer_input_indices.clear()
            self.bindings = self.plan = self.repeat_key = None
            self.tiles.clear()
            self.public_shapes = ()
            self.phase = "idle"

    def check_available(self):
        """Guard installation changes and reentrant forward calls."""
        if self.phase != "idle":
            raise RuntimeError(
                f"Streaming image is active ({self.phase}). Complete backward or "
                "call release_slide_state() before starting another image."
            )

    def can_replace(self, image, mask, key):
        """Only identical completed evaluation reads may supersede a pending pass."""
        return (
            self.phase == "pending" and key is not None and key == self.repeat_key
            and image is self.active_source_image and mask is self.active_reducer_mask
            and tensor_version(image) == self.active_source_image_version
        )

    def open_image(self, bindings, plan):
        """Pair all image callbacks even if replay starts considerably later."""
        self.plan = plan
        self.bindings = bindings
        self.cleanup.enter_context(bindings.image(plan))

    def tile_context(self, index, y, x, sides):
        """Snapshot one tile's input-pixel coordinates without payload references."""
        box = Box(y, self.plan.tile_height, x, self.plan.tile_width, sides)
        return TileContext(self.plan, self.phase, index, box)

    def validate_replay_shape(self, shape):
        """Reject a different NCHW extent before replay can consume any state."""
        validate_image_shape(shape)
        if tuple(shape) != self.source_shape:
            raise ValueError(
                f"Replay input shape {tuple(shape)} differs from forward "
                f"{self.source_shape}"
            )

    def validate_replay_inputs(self, image, mask):
        """Check retained versions and accept value-identical detached copies.

        An omitted mask uses the original selection. Only substitutions need a
        full equality check, which can synchronize a CUDA device.
        """
        self.validate_replay_shape(image.shape)
        for name, original, version, supplied in (
            ("image", self.active_source_image, self.active_source_image_version, image),
            ("mask", self.active_reducer_mask, self.mask_version, mask),
        ):
            if original is not None and (version is None or tensor_version(original) != version):
                raise ValueError(f"Forward {name} has changed or lacks a version counter")
            if supplied is original or (name == "mask" and supplied is None):
                continue
            if (original is None or supplied.is_inference()
                    or supplied.dtype != original.dtype or supplied.device != original.device
                    or supplied.shape != original.shape or not torch.equal(supplied, original)):
                raise ValueError(f"Replay {name} differs from forward")
