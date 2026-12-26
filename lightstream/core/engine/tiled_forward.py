"""Run a forward pass over image tiles and manage retained slide state.

Input images use NCHW layout; a mask limits the reducer domain.
"""

from ._shared import (B_DIM, C_DIM, H_DIM, W_DIM, logger, math, torch)

from .tiled_forward_state import TiledForwardState
from .image_tile_plan import ImageTilePlan
from .input_saliency import initialize_input_saliency

class TiledForwardMixin:
    """Validate input alignment and release retained tiled-run state.

    Notes
    -----
    Input images use NCHW layout; a mask limits the reducer domain.
    """
    def validate_input_alignment(self, image):
        """Raise early when an input is not on the required internal lattice."""
        height, width = int(image.shape[H_DIM]), int(image.shape[W_DIM])
        align_h, align_w = self.required_input_alignment
        next_height = math.ceil(height / align_h) * align_h
        next_width = math.ceil(width / align_w) * align_w
        if (height, width) != (next_height, next_width):
            raise ValueError(
                "Input spatial shape is not aligned: "
                f"received=({height}, {width}), required_alignment=({align_h}, {align_w}), "
                f"next_valid_padded_shape=({next_height}, {next_width})"
            )

    def release_slide_state(self):
        """Release spatial tensors after a completed backward or inference forward."""
        state = self._forward_state
        for reducer, reducer_state in state.reducer_states.items():
            reducer.bind_run_state(reducer_state)
        state.image = None
        state.active_reducer_mask = None
        state.active_reducer_mask_image = None
        state.active_source_image = None
        state.active_source_image_version = None
        state.normalized_reducer_mask = None
        state.prepared_reducer_domain_masks.clear()
        state.dense_claimed_boxes.clear()
        for reducer in self._forward_state.reducer_head_map.values():
            reducer.release_slide_state()
            reducer._last_inputs = None
            reducer._last_output = None
        state.reducer_head_map.clear()
        state.reducer_input_indices.clear()
        state.reducer_states.clear()


def tiled_forward(self, image, result_on_cpu=False, mask=None, validate_input_alignment=False):
    """Run and stitch the input image tiles.

    Notes
    -----
    Replaces the previous forward state and retains the source image, tile plan,
    mask and reducer state needed by backward replay. The mask selects the
    reducer domain; output tensors follow the model's public structure.

    See Also
    --------
    StreamingEngine.forward : Public arguments, shapes and return value.
    """
    if validate_input_alignment or self.geometry.requires_aligned_input:
        self.validate_input_alignment(image)
    self._forward_state = TiledForwardState()
    self._forward_state.active_source_image = image
    self._forward_state.active_source_image_version = (
        None if torch.is_inference_mode_enabled() else image._version
    )
    if self.copy_to_gpu:
        image = image.to(self.device, non_blocking=True)
    self._forward_state.active_reducer_mask = mask
    self._forward_state.active_reducer_mask_image = image
    self._forward_state.normalized_reducer_mask = None
    self._forward_state.prepared_reducer_domain_masks = {}

    tile_height = self.tile_shape[H_DIM]
    tile_width = self.tile_shape[W_DIM]

    valid_output_heights, valid_output_widths = self._compute_valid_output_sizes()
    output_heights, output_widths = self._compute_full_output_sizes(image)
    self._forward_state.output_heights = output_heights
    self._forward_state.output_widths = output_widths
    valid_input_height, valid_input_width = self._compute_valid_input_step(
        valid_output_heights, valid_output_widths
    )
    n_rows, n_cols = self._compute_tile_grid(
        image_height=image.shape[H_DIM],
        image_width=image.shape[W_DIM],
        tile_height=tile_height,
        tile_width=tile_width,
        valid_input_height=valid_input_height,
        valid_input_width=valid_input_width,
    )

    if self.gather_input_gradient:
        initialize_input_saliency(self, image)

    self._forward_state.tiles = []
    internal_alignment = self._compute_internal_alignment()
    logger.debug(
        "Forward tiling step: valid_input_height=%s, valid_input_width=%s, tiles=%sx%s=%s, internal_alignment=%s",
        valid_input_height,
        valid_input_width,
        n_rows,
        n_cols,
        n_rows * n_cols,
        internal_alignment,
    )

    result_device = torch.device("cpu") if result_on_cpu else self.device
    forward_ctx = self._forward_state
    forward_ctx.image = image
    forward_ctx.plan = ImageTilePlan(
        image_height=int(image.shape[H_DIM]), image_width=int(image.shape[W_DIM]),
        tile_height=tile_height, tile_width=tile_width,
        valid_input_height=valid_input_height, valid_input_width=valid_input_width,
        n_rows=n_rows, n_cols=n_cols, alignment=internal_alignment,
    )
    forward_ctx.output_heights = output_heights
    forward_ctx.output_widths = output_widths
    forward_ctx.result_device = result_device
    for reducer in self._streaming_reducers:
        if hasattr(reducer, "new_run_state"):
            state = reducer.new_run_state()
            forward_ctx.reducer_states[reducer] = state
            reducer.bind_run_state(state)
    self._forward_state.tiles = forward_ctx.tiles
    self._forward_state.reducer_head_map = {}
    self._forward_state.reducer_input_indices = {}
    reducers_initialized = False
    outputs, allocate_non_reducer_outputs = self._prepare_forward_outputs(
        image=forward_ctx.image,
        output_heights=forward_ctx.output_heights,
        output_widths=forward_ctx.output_widths,
        result_device=forward_ctx.result_device,
    )

    last_sides = None
    with torch.no_grad():
        for input_y, input_x, sides in forward_ctx.plan:
            last_sides = sides
            self._forward_state.tiles.append((input_y, input_x, sides))
            self._log_and_validate_tile_start(input_y, input_x, sides, internal_alignment)
            tile, tile_outputs = self._run_forward_tile(
                forward_ctx.image,
                input_y,
                input_x,
                forward_ctx.plan.tile_height,
                forward_ctx.plan.tile_width,
            )

            self._resolve_reducer_head_map(tile_outputs)
            allocate_non_reducer_outputs()

            if self._forward_state.reducer_head_map and not reducers_initialized:
                for head_idx, reducer in self._forward_state.reducer_head_map.items():
                    reducer.start_stream(
                        output_height=forward_ctx.output_heights[head_idx],
                        output_width=forward_ctx.output_widths[head_idx],
                        batch_size=forward_ctx.image.shape[B_DIM],
                        channels=self.geometry.tile_output_shapes[head_idx][C_DIM],
                        device=self.device,
                        dtype=self.dtype,
                        debug_replay=self.debug_reducer_replay,
                    )
                reducers_initialized = True

            if torch.backends.cudnn.benchmark:
                torch.cuda.empty_cache()

            self._stitch_forward_outputs(
                outputs,
                tile_outputs,
                input_y,
                input_x,
                sides,
                user_mask=self._forward_state.active_reducer_mask,
            )
            del tile

    assert (
        last_sides is not None and last_sides.bottom and last_sides.right
    ), "It seems like we could not reconstruct all output"
    self._log_forward_tile_starts()

    self._validate_reducer_head_map_resolved()

    del image
    self._saved_tensors = {}
    for idx, reducer in self._forward_state.reducer_head_map.items():
        outputs[idx] = reducer.finish_stream().to(result_device)

    public_indices = self._public_output_indices()
    self._validate_public_output_indices(public_indices)
    expected_flat_outputs = self._count_tensors_in_spec(self.geometry.output_spec)
    if len(public_indices) != expected_flat_outputs:
        raise RuntimeError(
            f"Public output index count mismatch: expected={expected_flat_outputs}, "
            f"actual={len(public_indices)}; {self._public_output_debug_context(public_indices)}"
        )
    self._validate_public_forward_outputs(outputs, public_indices)
    materialized_outputs = [outputs[idx] for idx in public_indices]

    output, final_idx = self._unflatten_output_structure(materialized_outputs, self.geometry.output_spec)
    assert final_idx == len(materialized_outputs)
    if torch.is_inference_mode_enabled():
        self.release_slide_state()
    return output
