"""Run a forward pass over image tiles and manage retained slide state.

Input images use NCHW layout; a mask limits the reducer domain.
"""

import math

import torch

from lightstream.core.geometry import B_DIM, C_DIM, H_DIM, W_DIM

from ._shared import _is_backward_streaming_module
from .image_tile_plan import ImageTilePlan
from .lifecycle import LifecycleBindings
from .state import ForwardState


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
        """End a pending image explicitly when the caller discards replay."""
        state = self._forward_state
        if getattr(state, "phase", "idle") == "backward":
            # The legacy traversal releases at its tail. Close after end_pass.
            return
        if getattr(state, "phase", "idle") not in ("idle", "pending"):
            raise RuntimeError("Cannot release an active forward or cleanup")
        self._close_forward_state()

    def _close_forward_state(self, error=None):
        """Unwind a delayed image, preserving the original exception on failure."""
        state = self._forward_state
        try:
            if isinstance(state, ForwardState):
                state.close(error)
            else:
                # Legacy assembly callers use the original payload container.
                for reducer, payload in state.reducer_states.items():
                    release_reducer(reducer, payload)
                state.dense_claimed_boxes.clear()
        finally:
            self._forward_state = ForwardState()
            self._saved_tensors = {}
            self.__dict__.pop("_backward_head_seen_indices", None)

    def _plan_image(self, image):
        """Compute the bound head sizes and aligned traversal in input pixels."""
        tile_height = self.tile_shape[H_DIM]
        tile_width = self.tile_shape[W_DIM]

        valid_output_heights, valid_output_widths = self._compute_valid_output_sizes()
        output_heights, output_widths = self._compute_full_output_sizes(image)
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
        internal_alignment = self._compute_internal_alignment()
        plan = ImageTilePlan(
            image_height=int(image.shape[H_DIM]), image_width=int(image.shape[W_DIM]),
            tile_height=tile_height, tile_width=tile_width,
            valid_input_height=valid_input_height, valid_input_width=valid_input_width,
            n_rows=n_rows, n_cols=n_cols, alignment=internal_alignment,
        )
        return plan, output_heights, output_widths

    def _evaluate_tile(self, context):
        """Transfer and normalize one NCHW view, then flatten the raw payloads."""
        box = context.input_box
        tile = self._forward_state.image[:, :, box.y:box.y + box.height, box.x:box.x + box.width]
        if not self.copy_to_gpu:
            tile = tile.to(self.device, non_blocking=True)
        if self.should_normalize:
            tile = self._normalize_on_gpu(tile)
        # LayerNorm and LayerScale still consume the legacy location field.
        for layer in self._location_layers:
            layer.input_loc = box
        outputs, _ = self._flatten_output_structure(self.stream_module(tile))
        return outputs

    def _assemble_image(self, state):
        """Stitch dense heads and accumulate terminal statistics under one pass."""
        with state.bindings.pass_(state.plan, "forward"):
            return self._assemble_outputs(state)

    def _assemble_outputs(self, state):
        """Allocate once per head and finalize reducers before ending the pass."""
        plan = state.plan
        outputs, allocate_non_reducer_outputs = self._prepare_forward_outputs(
            image=state.image,
            output_heights=state.output_heights,
            output_widths=state.output_widths,
            result_device=state.result_device,
        )
        last_sides = None
        with torch.no_grad():
            for index, (input_y, input_x, sides) in enumerate(plan):
                last_sides = sides
                state.tiles.append((input_y, input_x, sides))
                self._log_and_validate_tile_start(input_y, input_x, sides, plan.alignment)
                context = state.tile_context(index, input_y, input_x, sides)
                with state.bindings.tile(context):
                    try:
                        tile_outputs = self._evaluate_tile(context)
                        self._resolve_reducer_head_map(tile_outputs)
                    finally:
                        clear_tile_references(self._streaming_reducers)
                    allocate_non_reducer_outputs()

                    if index == 0:
                        for head_idx, reducer in state.reducer_head_map.items():
                            reducer.start_stream(
                                output_height=state.output_heights[head_idx],
                                output_width=state.output_widths[head_idx],
                                batch_size=state.image.shape[B_DIM],
                                channels=self.geometry.tile_output_shapes[head_idx][C_DIM],
                                device=self.device,
                                dtype=self.dtype,
                                debug_replay=self.debug_reducer_replay,
                            )

                    self._stitch_forward_outputs(
                        outputs,
                        tile_outputs,
                        input_y,
                        input_x,
                        sides,
                        user_mask=state.active_reducer_mask,
                    )
                    del tile_outputs

        if not last_sides or not last_sides.bottom or not last_sides.right:
            raise RuntimeError("The forward traversal did not reach the bottom-right image edge")
        self._log_forward_tile_starts()
        self._validate_reducer_head_map_resolved()

        for idx, reducer in state.reducer_head_map.items():
            outputs[idx] = reducer.finish_stream().to(state.result_device)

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
        if final_idx != len(materialized_outputs):
            raise RuntimeError("Output reconstruction did not consume all public heads")
        return output


def clear_tile_references(reducers):
    """Drop adapter identity-discovery references once the slots are known."""
    for reducer in reducers:
        reducer._last_inputs = None
        reducer._last_output = None


def release_reducer(reducer, payload):
    """Free one adapter's image data even if it never produced a public head."""
    try:
        reducer.bind_run_state(payload)
        reducer.release_slide_state()
    finally:
        clear_tile_references((reducer,))


def bind_reducers(state, reducers):
    """Keep replay statistics separate from lifecycle coordinates."""
    for reducer in reducers:
        payload = reducer.new_run_state()
        state.reducer_states[reducer] = payload
        state.cleanup.callback(release_reducer, reducer, payload)
        reducer.bind_run_state(payload)


def bind_lifecycle(model):
    """Discover optional callbacks and legacy location consumers once."""
    modules = tuple(model.modules())
    locations = tuple(
        layer for layer in modules
        if _is_backward_streaming_module(layer) and not hasattr(layer, "begin_tile")
    )
    return LifecycleBindings(modules), locations
