"""Replay forward tiles to accumulate parameter and optional input gradients.

Replay accumulates gradients across overlapping input tiles.
"""

from dataclasses import dataclass
import logging
import math

import torch

from lightstream.core.geometry import Box, H_DIM, Sides, W_DIM, _new_value_indices
from lightstream.core.outputs import _flatten_output_structure

from .assembly import _slice_reducer_mask
from .planning import ImageTilePlan
from .saliency import capture_input_gradient

logger = logging.getLogger(__name__)


def _single_head_traversal(geometry, alignment, image, grad_tensors, tile_height, tile_width, *, debug=False):
    """Keep the original output-space edge snap for unrecorded single heads."""
    grad_lost = geometry.tile_gradient_lost
    output_height = geometry.tile_output_shape[H_DIM]
    output_width = geometry.tile_output_shape[W_DIM]
    valid_grad_height = (tile_height - grad_lost.top - grad_lost.bottom) // int(geometry.output_stride[1])
    valid_grad_height *= int(geometry.output_stride[1])
    valid_grad_width = (tile_width - grad_lost.left - grad_lost.right) // int(geometry.output_stride[2])
    valid_grad_width *= int(geometry.output_stride[2])

    internal_align_h, internal_align_w = alignment
    valid_grad_height = max(
        internal_align_h,
        (valid_grad_height // internal_align_h) * internal_align_h,
    )
    valid_grad_width = max(
        internal_align_w,
        (valid_grad_width // internal_align_w) * internal_align_w,
    )

    logger.debug(
        "Backward single-head tiling step: valid_grad_height=%s, valid_grad_width=%s, internal_alignment=(%s, %s)",
        valid_grad_height,
        valid_grad_width,
        internal_align_h,
        internal_align_w,
    )

    n_rows = math.ceil(float(image.shape[H_DIM] - grad_lost.top - grad_lost.bottom) / float(valid_grad_height))
    n_cols = math.ceil(float(image.shape[W_DIM] - grad_lost.left - grad_lost.right) / float(valid_grad_width))

    if image.shape[W_DIM] <= tile_width:
        n_cols = 1
    if image.shape[H_DIM] <= tile_height:
        n_rows = 1

    base_grad = grad_tensors[0]
    tile_iter = []
    for row in range(n_rows):
        for col in range(n_cols):
            output_y = row * valid_grad_height // int(geometry.output_stride[1])
            output_x = col * valid_grad_width // int(geometry.output_stride[2])

            sides_top = row == 0
            sides_left = col == 0
            sides_bottom = output_y + output_height >= base_grad.shape[H_DIM]
            sides_right = output_x + output_width >= base_grad.shape[W_DIM]

            if sides_bottom:
                output_y = max(base_grad.shape[H_DIM] - output_height, 0)
            if sides_right:
                output_x = max(base_grad.shape[W_DIM] - output_width, 0)

            input_y = int(output_y * int(geometry.output_stride[1]))
            input_x = int(output_x * int(geometry.output_stride[2]))
            sides = Sides(sides_left, sides_top, sides_right, sides_bottom)
            logger.debug(
                "Backward single-head tile start: y=%s, x=%s, sides=%s, internal_alignment=(%s, %s)",
                input_y,
                input_x,
                sides,
                internal_align_h,
                internal_align_w,
            )
            if debug or logger.isEnabledFor(logging.DEBUG):
                if not sides.bottom:
                    assert input_y % internal_align_h == 0, (
                        f"Backward single-head non-bottom-edge tile y-start {input_y} "
                        f"is not a multiple of internal alignment {internal_align_h}"
                    )
                if not sides.right:
                    assert input_x % internal_align_w == 0, (
                        f"Backward single-head non-right-edge tile x-start {input_x} "
                        f"is not a multiple of internal alignment {internal_align_w}"
                    )
            tile_iter.append((input_y, input_x, sides))

    plan = ImageTilePlan(
        int(image.shape[H_DIM]), int(image.shape[W_DIM]), tile_height, tile_width,
        valid_grad_height, valid_grad_width, n_rows, n_cols, (internal_align_h, internal_align_w),
    )
    return plan, tile_iter


class ReplayHeads:
    """Map owned public queries to the tile tensors whose gradients are replayed."""

    def __init__(self, assembly, tile_shape):
        self.assembly = assembly
        self.tile_shape = tile_shape
        self.ownership = [Box(0, 0, 0, 0, None) for _ in assembly.geometry.tile_output_shapes]

    def _build_head_backward_pair(
        self,
        head_idx,
        head_output,
        tile_outputs,
        head_grad,
        tile_input_y,
        tile_input_x,
        sides,
        backward_ctx,
    ):
        """Build the tile output and corresponding gradient for one head.

        Parameters
        ----------
        head_idx : int
            Index of the output head in the flattened structure.
        head_output : torch.Tensor
            Output tensor for one head on the current tile.
        tile_outputs : list of torch.Tensor
            Flat output tensors produced by the current tile.
        head_grad : torch.Tensor
            Gradient tensor for one output head.
        tile_input_y : int
            Vertical input-tile origin in image pixels.
        tile_input_x : int
            Horizontal input-tile origin in image pixels.
        sides : Sides
            Flags identifying tile edges that touch the image boundary.
        backward_ctx : ReplayInputs
            Replay context for the current backward tile.
        """
        head_lost = self.assembly._get_tile_lost_for_sides(sides, self.assembly.geometry.tile_output_lost_all[head_idx])
        head_tile_height = head_output.shape[H_DIM]
        head_tile_width = head_output.shape[W_DIM]
        head_output_y, head_output_x, is_reducer_head = self.assembly._build_head_output_window(
            head_idx=head_idx,
            tile_input_y=tile_input_y,
            tile_input_x=tile_input_x,
            sides=sides,
            output_heights=self.assembly.state.output_heights,
            output_widths=self.assembly.state.output_widths,
            head_grad=head_grad,
            tile_output_shape=head_output.shape,
        )

        if is_reducer_head:
            gradient = self.assembly._build_reducer_gradient(head_grad)
        else:
            gradient = self.assembly._slice_non_reducer_gradient(
                head_grad=head_grad,
                head_output_y=head_output_y,
                head_output_x=head_output_x,
                head_tile_height=head_tile_height,
                head_tile_width=head_tile_width,
            )

        trimmed_output = self.assembly._trim_head_output(head_output, head_lost)
        trimmed_output = trimmed_output.to(self.assembly.device, non_blocking=True)

        if is_reducer_head:
            return self._build_reducer_backward_pair(
                head_idx=head_idx,
                trimmed_output=trimmed_output,
                tile_outputs=tile_outputs,
                gradient=gradient,
                tile_input_y=tile_input_y,
                tile_input_x=tile_input_x,
                sides=sides,
                output_y=head_output_y + head_lost.top,
                output_x=head_output_x + head_lost.left,
            )

        paired_output, paired_gradient = self._build_non_reducer_backward_pair(
            trimmed_output=trimmed_output,
            gradient=gradient,
            head_lost=head_lost,
            image=backward_ctx.image,
        )
        output_loc = Box(
            head_output_y + head_lost.top,
            0,
            head_output_x + head_lost.left,
            0,
            sides,
        )
        owned, updated = _new_value_indices(
            paired_output.shape,
            output_loc,
            self.ownership[head_idx],
        )
        self.ownership[head_idx] = updated
        return (
            paired_output[
                :,
                :,
                owned.y : owned.y + owned.height,
                owned.x : owned.x + owned.width,
            ],
            paired_gradient[
                :,
                :,
                owned.y : owned.y + owned.height,
                owned.x : owned.x + owned.width,
            ],
        )

    def _build_non_reducer_backward_pair(self, trimmed_output, gradient, head_lost, image):
        """Pair a trimmed spatial output with the matching gradient slice.

        Parameters
        ----------
        trimmed_output : torch.Tensor
            Output tile with invalid borders removed.
        gradient : torch.Tensor
            Gradient tensor for the current output region.
        head_lost : Lost
            Invalid border widths for this output head.
        image : torch.Tensor
            Input tensor in NCHW layout.
        """
        trimmed_grad = gradient[
            :,
            :,
            head_lost.top : gradient.shape[H_DIM] - head_lost.bottom,
            head_lost.left : gradient.shape[W_DIM] - head_lost.right,
        ]

        if (
            trimmed_grad.shape[H_DIM] != trimmed_output.shape[H_DIM]
            or trimmed_grad.shape[W_DIM] != trimmed_output.shape[W_DIM]
        ):
            assert image.shape[H_DIM] < self.tile_shape[H_DIM] or image.shape[W_DIM] < self.tile_shape[W_DIM]
            trimmed_grad = trimmed_grad[:, :, 0 : trimmed_output.shape[H_DIM], 0 : trimmed_output.shape[W_DIM]]

        return trimmed_output, trimmed_grad

    def _build_reducer_backward_pair(
        self,
        head_idx,
        trimmed_output,
        tile_outputs,
        gradient,
        tile_input_y,
        tile_input_x,
        sides,
        output_y,
        output_x,
    ):
        """Build the output and gradient used for reducer replay.

        Parameters
        ----------
        head_idx : int
            Index of the output head in the flattened structure.
        trimmed_output : torch.Tensor
            Output tile with invalid borders removed.
        tile_outputs : list of torch.Tensor
            Flat output tensors produced by the current tile.
        gradient : torch.Tensor
            Gradient tensor for the current output region.
        tile_input_y : int
            Vertical input-tile origin in image pixels.
        tile_input_x : int
            Horizontal input-tile origin in image pixels.
        sides : Sides
            Flags identifying tile edges that touch the image boundary.
        output_y : int
            Vertical origin in output pixels.
        output_x : int
            Horizontal origin in output pixels.
        """
        reducer = self.assembly.state.reducer_head_map[head_idx]
        ordered_indices = self.assembly.state.reducer_input_indices.get(head_idx, (head_idx,))
        if len(ordered_indices) == 1:
            reducer_input_tiles = trimmed_output
            common_dst_box = (
                int(output_y),
                int(output_y + trimmed_output.shape[H_DIM]),
                int(output_x),
                int(output_x + trimmed_output.shape[W_DIM]),
            )
        else:
            (
                valid_input_tiles,
                _common_loc,
                common_dst_box,
            ) = self.assembly._align_reducer_input_tiles(
                head_idx=head_idx,
                tile_outputs=tile_outputs,
                ordered_indices=ordered_indices,
                tile_input_y=tile_input_y,
                tile_input_x=tile_input_x,
                sides=sides,
            )
            reducer_input_tiles = tuple(t.to(self.assembly.device, non_blocking=True) for t in valid_input_tiles)

        dst_y0, dst_y1, dst_x0, dst_x1 = common_dst_box
        ref = reducer_input_tiles[0] if isinstance(reducer_input_tiles, (tuple, list)) else reducer_input_tiles
        reducer_domain_mask = self.assembly._get_prepared_reducer_domain_mask(head_idx)
        valid_mask = _slice_reducer_mask(
            reducer_domain_mask,
            dst_y0,
            dst_y1,
            dst_x0,
            dst_x1,
            context=f"backward reducer head {head_idx}",
            expected_shape=(ref.shape[H_DIM], ref.shape[W_DIM]),
        )
        # Reducer forward accumulation owns only the first occurrence of each
        # global position.  Apply that ownership to the backward surrogate as
        # well, so both the value/classifier and attention-logit branches see
        # zero gradient for overlap before their per-tile networks run.
        valid_mask = reducer.claim_backward_region(
            (dst_y0, dst_y1, dst_x0, dst_x1), valid_mask
        )

        reduced_output, reduced_grad = reducer.build_backward_pair(
            reducer_input_tiles,
            gradient,
            input_y=int(tile_input_y),
            input_x=int(tile_input_x),
            sides=sides,
            valid_mask=valid_mask,
        )

        return reduced_output, reduced_grad


@dataclass(frozen=True)
class ReplayInputs:
    """Hold image and output geometry for backward tile replay.

    Attributes
    ----------
    image : torch.Tensor
        Source image in NCHW layout.
    grad_tensors : list
        Flattened internal head gradients; auxiliary heads may contain None.
    heads : ReplayHeads
        Per-head output and ownership information for this replay.
    """
    image: torch.Tensor
    grad_tensors: list
    heads: ReplayHeads


def replay_heads(tile_output, backward_ctx, input_y, input_x, sides):
    """Pair every owned query once and let autograd sum common input dependencies."""
    heads = backward_ctx.heads
    tile_outputs, _ = _flatten_output_structure(tile_output)

    trimmed_outputs = []
    trimmed_grads = []
    for idx, head_output in enumerate(tile_outputs):
        head_grad = backward_ctx.grad_tensors[idx]
        if head_grad is None:
            continue
        paired_output, paired_grad = heads._build_head_backward_pair(
            head_idx=idx,
            head_output=head_output,
            tile_outputs=tile_outputs,
            head_grad=head_grad,
            tile_input_y=input_y,
            tile_input_x=input_x,
            sides=sides,
            backward_ctx=backward_ctx,
        )
        trimmed_outputs.append(paired_output)
        trimmed_grads.append(paired_grad)

    torch.autograd.backward(trimmed_outputs, trimmed_grads)


def map_gradients(grad, specification, public_indices, shapes, reducer_heads, head_count):
    """Check all public leaves before binding one-shot state or adding gradients.

    Shapes are keyed by internal slot. Hidden positional reducer inputs remain
    empty here because the adapter pairs their gradients together on each tile.
    """
    grad_tensors, grad_spec = _flatten_output_structure(grad)
    if grad_spec != specification:
        raise ValueError("Gradient output structure does not match streaming output structure")

    if len(grad_tensors) != len(public_indices):
        raise ValueError(
            f"Gradient tensor count mismatch: expected={len(public_indices)}, "
            f"actual={len(grad_tensors)}, public_indices={public_indices}"
        )

    internal_grad_tensors = [None] * head_count
    for public_grad, internal_idx in zip(grad_tensors, public_indices):
        expected = shapes[internal_idx]
        if tuple(public_grad.shape) != expected:
            kind = "Reducer-backed head" if internal_idx in reducer_heads else "Spatial head"
            raise ValueError(
                f"{kind} expects gradient of shape {expected} at index {internal_idx}, "
                f"got {tuple(public_grad.shape)}"
            )
        internal_grad_tensors[internal_idx] = public_grad

    return internal_grad_tensors


def reset_replay_layer(layer):
    """Drop the tile cursor after the last autograd use, even on failure."""
    try:
        layer.input_loc = None
    finally:
        layer.reset()


def run_backward_tile(engine, backward_ctx, input_y, input_x, sides):
    """Replay one tile and accumulate its owned output gradients."""
    input_loc = Box(input_y, backward_ctx.heads.tile_shape[-2], input_x, backward_ctx.heads.tile_shape[-1], sides)
    tile = backward_ctx.image[
        :,
        :,
        input_y : input_y + backward_ctx.heads.tile_shape[-2],
        input_x : input_x + backward_ctx.heads.tile_shape[-1],
    ]


    if not engine.copy_to_gpu:
        tile = tile.to(engine.device, non_blocking=True)

    if engine.should_normalize:
        tile = engine._normalize_on_gpu(tile)

    capture = getattr(engine, "_input_saliency", None)
    with capture_input_gradient(capture, tile, input_loc, engine.saliency_input_module) as tile:
        use_cuda_autocast = (
            engine.device.type == "cuda"
            and torch.cuda.is_available()
            and engine.dtype in (torch.float16, torch.bfloat16)
        )
        if use_cuda_autocast:
            with torch.autocast(device_type="cuda", dtype=engine.dtype):
                tile_output = engine.stream_module(tile)
        else:
            tile_output = engine.stream_module(tile)
        replay_heads(tile_output, backward_ctx, input_y, input_x, sides)
