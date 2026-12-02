from ._shared import (BackwardContext, Box, H_DIM, Lost, Sides, W_DIM, _is_backward_streaming_module, _new_value_indices, copy, logger, logging, math, torch)

class TiledBackwardMixin:
    def _prepare_backward_tile_iter_single_head(self, image, grad_tensors, tile_height, tile_width):
        grad_lost = self.geometry.tile_gradient_lost
        output_height = self.geometry.tile_output_shape[H_DIM]
        output_width = self.geometry.tile_output_shape[W_DIM]
        valid_grad_height = (tile_height - grad_lost.top - grad_lost.bottom) // int(self.geometry.output_stride[1])
        valid_grad_height *= int(self.geometry.output_stride[1])
        valid_grad_width = (tile_width - grad_lost.left - grad_lost.right) // int(self.geometry.output_stride[2])
        valid_grad_width *= int(self.geometry.output_stride[2])

        internal_align_h, internal_align_w = self._compute_internal_alignment()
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
                output_y = row * valid_grad_height // int(self.geometry.output_stride[1])
                output_x = col * valid_grad_width // int(self.geometry.output_stride[2])

                sides_top = row == 0
                sides_left = col == 0
                sides_bottom = output_y + output_height >= base_grad.shape[H_DIM]
                sides_right = output_x + output_width >= base_grad.shape[W_DIM]

                if sides_bottom:
                    output_y = max(base_grad.shape[H_DIM] - output_height, 0)
                if sides_right:
                    output_x = max(base_grad.shape[W_DIM] - output_width, 0)

                input_y = int(output_y * int(self.geometry.output_stride[1]))
                input_x = int(output_x * int(self.geometry.output_stride[2]))
                sides = Sides(sides_left, sides_top, sides_right, sides_bottom)
                logger.debug(
                    "Backward single-head tile start: y=%s, x=%s, sides=%s, internal_alignment=(%s, %s)",
                    input_y,
                    input_x,
                    sides,
                    internal_align_h,
                    internal_align_w,
                )
                if getattr(self, "debug_backward_tile_alignment", False) or logger.isEnabledFor(logging.DEBUG):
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

        return tile_iter
    def _prepare_backward_tile_iter_multi_head(
        self,
        image,
        n_rows,
        n_cols,
        valid_input_height,
        valid_input_width,
        tile_height,
        tile_width,
    ):
        return list(
            self._iter_input_tiles(
                image=image,
                n_rows=n_rows,
                n_cols=n_cols,
                valid_input_height=valid_input_height,
                valid_input_width=valid_input_width,
                tile_height=tile_height,
                tile_width=tile_width,
            )
        )
    def _run_backward_tile(self, backward_ctx, input_y, input_x, sides):
        input_loc = Box(input_y, backward_ctx.tile_height, input_x, backward_ctx.tile_width, sides)
        tile = backward_ctx.image[
            :,
            :,
            input_y : input_y + backward_ctx.tile_height,
            input_x : input_x + backward_ctx.tile_width,
        ]

        self._saved_tensors = {}

        if not self.copy_to_gpu:
            tile = tile.to(self.device, non_blocking=True)

        for mod in self.stream_module.modules():
            if _is_backward_streaming_module(mod):
                mod.input_loc = input_loc

        if self.should_normalize:
            tile = self._normalize_on_gpu(tile)

        if self.gather_input_gradient:
            # A tile sliced from an input that already requires gradients is a
            # non-leaf view whose flag cannot be assigned. It already tracks
            # gradients, so only opt in explicitly for tiles from ordinary
            # inference inputs.
            if not tile.requires_grad:
                tile.requires_grad_(True)
            if self.saliency_input_module is None:
                tile = tile.detach().requires_grad_(True)
                saliency_tile = tile
            else:
                self.saliency_old_indices = copy.deepcopy(self.saliency_input_module.seen_indices)

        use_cuda_autocast = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.dtype in (torch.float16, torch.bfloat16)
        )
        if use_cuda_autocast:
            with torch.autocast(device_type="cuda", dtype=self.dtype):
                tile_output = self.stream_module(tile)
        else:
            tile_output = self.stream_module(tile)
        tile_outputs, _ = self._flatten_output_structure(tile_output)

        del tile

        trimmed_outputs = []
        trimmed_grads = []
        for idx, head_output in enumerate(tile_outputs):
            head_grad = backward_ctx.grad_tensors[idx]
            if head_grad is None:
                continue
            paired_output, paired_grad = self._build_head_backward_pair(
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
        if self.gather_input_gradient and self.saliency_input_module is None:
            if saliency_tile.grad is not None:
                gradient = saliency_tile.grad.detach().cpu()
                destination = (..., slice(input_y, input_y + gradient.shape[-2]),
                               slice(input_x, input_x + gradient.shape[-1]))
                self.saliency_map[destination] += gradient
                if hasattr(self, "saliency_coverage_map"):
                    self.saliency_coverage_map[destination] = True
                    self.saliency_nonzero_coverage_map[destination] |= gradient.ne(0)

        del tile_output
        del trimmed_grads
        del trimmed_outputs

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
        head_lost = self._get_tile_lost_for_sides(sides, self.geometry.tile_output_lost_all[head_idx])
        head_tile_height = self.geometry.tile_output_shapes[head_idx][H_DIM]
        head_tile_width = self.geometry.tile_output_shapes[head_idx][W_DIM]
        head_output_y, head_output_x, is_reducer_head = self._build_head_output_window(
            head_idx=head_idx,
            tile_input_y=tile_input_y,
            tile_input_x=tile_input_x,
            sides=sides,
            output_heights=backward_ctx.output_heights,
            output_widths=backward_ctx.output_widths,
            head_grad=head_grad,
        )

        if is_reducer_head:
            gradient = self._build_reducer_gradient(head_grad)
        else:
            gradient = self._slice_non_reducer_gradient(
                head_grad=head_grad,
                head_output_y=head_output_y,
                head_output_x=head_output_x,
                head_tile_height=head_tile_height,
                head_tile_width=head_tile_width,
            )

        trimmed_output = self._trim_head_output(head_output, head_lost)
        trimmed_output = trimmed_output.to(self.device, non_blocking=True)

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
            self._backward_head_seen_indices[head_idx],
        )
        self._backward_head_seen_indices[head_idx] = updated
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
        reducer = self._forward_state.reducer_head_map[head_idx]
        ordered_indices = self._forward_state.reducer_input_indices.get(head_idx, (head_idx,))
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
            ) = self._align_reducer_input_tiles(
                head_idx=head_idx,
                tile_outputs=tile_outputs,
                ordered_indices=ordered_indices,
                tile_input_y=tile_input_y,
                tile_input_x=tile_input_x,
                sides=sides,
            )
            reducer_input_tiles = tuple(t.to(self.device, non_blocking=True) for t in valid_input_tiles)

        dst_y0, dst_y1, dst_x0, dst_x1 = common_dst_box
        ref = reducer_input_tiles[0] if isinstance(reducer_input_tiles, (tuple, list)) else reducer_input_tiles
        reducer_domain_mask = self._get_prepared_reducer_domain_mask(head_idx)
        valid_mask = self._slice_reducer_mask(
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
    def _get_tile_lost_for_sides(self, sides, output_lost=None):
        output_lost = self.geometry.tile_output_lost if output_lost is None else output_lost
        lost_top = output_lost.top if not sides.top else 0
        lost_bottom = output_lost.bottom if not sides.bottom else 0
        lost_left = output_lost.left if not sides.left else 0
        lost_right = output_lost.right if not sides.right else 0
        lost = Lost(lost_top, lost_left, lost_bottom, lost_right)
        return lost


def tiled_backward(self, image, grad, mask=None):
    """Perform backward pass with lightstream."""
    if self._forward_state is not None:
        for reducer, state in self._forward_state.reducer_states.items():
            reducer.bind_run_state(state)
    if self.copy_to_gpu:
        image = (self._forward_state.active_reducer_mask_image
                 if image is self._forward_state.active_source_image
                 and image._version == self._forward_state.active_source_image_version
                 and self._forward_state.active_reducer_mask_image is not None
                 else image.to(self.device, non_blocking=True))
    if mask is not None:
        if mask is not self._forward_state.active_reducer_mask or self._forward_state.active_reducer_mask_image is not image:
            self._forward_state.active_reducer_mask = mask
            self._forward_state.active_reducer_mask_image = image
            self._forward_state.normalized_reducer_mask = None
            self._forward_state.prepared_reducer_domain_masks = {}
    elif self._forward_state.active_reducer_mask_image is None:
        self._forward_state.active_reducer_mask_image = image

    plan = self._forward_state.plan
    if plan is not None and (plan.image_height, plan.image_width) == tuple(image.shape[-2:]):
        tile_height, tile_width = plan.tile_height, plan.tile_width
        output_heights = self._forward_state.output_heights
        output_widths = self._forward_state.output_widths
    else:
        # Retain the historical fallback for callers without a recorded plan.
        tile_height, tile_width = self.tile_shape[H_DIM], self.tile_shape[W_DIM]
        output_heights, output_widths = self._compute_full_output_sizes(image)
        self._forward_state.output_heights = output_heights
        self._forward_state.output_widths = output_widths

    grad_tensors, grad_spec = self._flatten_output_structure(grad)
    if grad_spec != self.geometry.output_spec:
        raise ValueError("Gradient output structure does not match streaming output structure")

    public_indices = self._public_output_indices()
    if len(grad_tensors) != len(public_indices):
        raise ValueError(
            f"Gradient tensor count mismatch: expected={len(public_indices)}, "
            f"actual={len(grad_tensors)}, public_indices={public_indices}"
        )

    internal_grad_tensors = [None] * len(self.geometry.tile_output_shapes)
    for public_grad, internal_idx in zip(grad_tensors, public_indices):
        internal_grad_tensors[internal_idx] = public_grad

    if plan is not None and self._forward_state.tiles and (plan.image_height, plan.image_width) == tuple(image.shape[-2:]):
        tile_iter = list(self._forward_state.tiles)
    elif len(self.geometry.tile_output_shapes) == 1:
        tile_iter = self._prepare_backward_tile_iter_single_head(
            image, internal_grad_tensors, tile_height, tile_width
        )
    else:
        valid_heights, valid_widths = self._compute_valid_output_sizes()
        step_height, step_width = self._compute_valid_input_step(valid_heights, valid_widths)
        n_rows, n_cols = self._compute_tile_grid(
            image_height=image.shape[H_DIM], image_width=image.shape[W_DIM],
            tile_height=tile_height, tile_width=tile_width,
            valid_input_height=step_height, valid_input_width=step_width,
        )
        tile_iter = self._prepare_backward_tile_iter_multi_head(
            image=image, n_rows=n_rows, n_cols=n_cols,
            valid_input_height=step_height, valid_input_width=step_width,
            tile_height=tile_height, tile_width=tile_width,
        )

    self._log_backward_tile_starts(tile_iter)
    self._validate_backward_tile_iter_matches_forward(tile_iter)

    self._validate_reducer_lifecycle_for_backward()

    backward_ctx = BackwardContext(
        image=image,
        grad_tensors=internal_grad_tensors,
        tile_height=tile_height,
        tile_width=tile_width,
        output_heights=output_heights,
        output_widths=output_widths,
    )
    # Output ownership is assigned once, at the replay head.  Keeping this
    # separate from layer-level dependency handling is essential for
    # shifted final tiles: both operands of a residual see the same owned
    # queries, while spatial operators may still propagate those queries
    # through halo locations owned as outputs by another tile.
    self._backward_head_seen_indices = [
        Box(0, 0, 0, 0, None) for _ in internal_grad_tensors
    ]

    # Reducers can own one-shot backward state even when debug assignment
    # validation is disabled (for example, a single global parameter
    # surrogate emitted across all replay tiles).
    for reducer in self._forward_state.reducer_head_map.values():
        reducer.start_backward_replay()

    last_sides = None
    for input_y, input_x, sides in tile_iter:
        last_sides = sides
        self._run_backward_tile(
            backward_ctx=backward_ctx,
            input_y=input_y,
            input_x=input_x,
            sides=sides,
        )

    if self.debug_reducer_replay:
        for idx, reducer in self._forward_state.reducer_head_map.items():
            reducer.validate_backward_replay_consumed(head_idx=idx)

    self._saved_tensors = {}
    del self._backward_head_seen_indices

    for mod in self.stream_module.modules():
        if _is_backward_streaming_module(mod):
            mod.input_loc = None
            mod.reset()

    assert (
        last_sides is not None and last_sides.right and last_sides.bottom
    ), "It seems like we could not reconstruct all output"
    self.release_slide_state()
