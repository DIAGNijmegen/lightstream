from .output_helpers import _count_tensors_in_spec, _flatten_output_structure, _normalize_reducer_mask, _slice_reducer_mask, _unflatten_output_structure
from ._shared import (B_DIM, Box, H_DIM, MappingProxyType, Sides, W_DIM, _is_backward_streaming_module, _resize_nearest_bool_mask, torch)

class ModelOutputsMixin:
    _normalize_reducer_mask = staticmethod(_normalize_reducer_mask)
    def _prepare_reducer_domain_mask(
        self,
        mask: torch.Tensor | None,
        head_idx: int,
        reducer: object,
        output_height: int,
        output_width: int,
    ) -> torch.Tensor | None:
        """Normalize and optionally resize a full user mask to one reducer output domain."""
        if mask is None:
            return None
        if self._forward_state.active_reducer_mask_image is None:
            raise RuntimeError("Reducer mask preparation requires the active forward/backward image context.")

        if self._forward_state.normalized_reducer_mask is None:
            self._forward_state.normalized_reducer_mask = self._normalize_reducer_mask(mask, self._forward_state.active_reducer_mask_image)
        normalized = self._forward_state.normalized_reducer_mask
        if normalized is None:
            return None

        expected_shape = (int(output_height), int(output_width))
        actual_shape = (int(normalized.shape[-2]), int(normalized.shape[-1]))
        if actual_shape == expected_shape:
            return normalized.to(device=self.device)

        if not getattr(reducer, "mask_resize", False):
            raise ValueError(
                f"Reducer mask for head_idx={head_idx} has spatial size {actual_shape}, "
                f"expected {expected_shape}. Enable mask_resize=True on the reducer to resize "
                "the full user mask into the reducer output domain before tile slicing."
            )
        mask_resize_mode = getattr(reducer, "mask_resize_mode", "nearest")
        if mask_resize_mode != "nearest":
            raise ValueError(
                f"Unsupported reducer mask_resize_mode '{mask_resize_mode}' for head_idx={head_idx}. "
                "Only 'nearest' is supported for streaming reducer mask resizing."
            )

        resized = _resize_nearest_bool_mask(normalized, output_height, output_width)
        return resized.to(device=self.device)
    def _get_prepared_reducer_domain_mask(self, head_idx: int) -> torch.Tensor | None:
        reducer = self._forward_state.reducer_head_map[head_idx]
        cache_key = (
            int(self._forward_state.output_heights[head_idx]),
            int(self._forward_state.output_widths[head_idx]),
            bool(getattr(reducer, "mask_resize", False)),
            getattr(reducer, "mask_resize_mode", "nearest"),
        )
        if cache_key not in self._forward_state.prepared_reducer_domain_masks:
            self._forward_state.prepared_reducer_domain_masks[cache_key] = self._prepare_reducer_domain_mask(
                self._forward_state.active_reducer_mask,
                head_idx,
                reducer,
                self._forward_state.output_heights[head_idx],
                self._forward_state.output_widths[head_idx],
            )
        return self._forward_state.prepared_reducer_domain_masks[cache_key]
    _slice_reducer_mask = staticmethod(_slice_reducer_mask)
    _flatten_output_structure = staticmethod(_flatten_output_structure)
    @property
    def output_strides(self):
        """Immutable spatial strides in the same order as flattened outputs."""
        return tuple(tuple(int(value) for value in stride[-2:]) for stride in self.geometry.output_stride_per_output)
    @property
    def required_input_alignment(self):
        """Spatial input lattice required by all internal downsampling layers."""
        return self.geometry.required_input_alignment
    @property
    def output_metadata(self):
        """Immutable diagnostic metadata for every flattened statistics output."""
        return self.geometry.output_metadata
    @property
    def named_output_strides(self):
        """Immutable mapping from stable output paths to spatial strides."""
        return MappingProxyType(
            {metadata["path"]: metadata["stride"] for metadata in self.geometry.output_metadata}
        )
    _unflatten_output_structure = staticmethod(_unflatten_output_structure)
    def _reducer_aux_indices(self) -> set[int]:
        aux_indices = set()
        for reducer_head, indices in self._forward_state.reducer_input_indices.items():
            if reducer_head in self._forward_state.reducer_head_map:
                aux_indices.update(indices[1:])
        return aux_indices
    def _public_output_indices(self) -> list[int]:
        reducer_aux_indices = self._reducer_aux_indices()
        return [idx for idx in range(len(self.geometry.tile_output_shapes)) if idx not in reducer_aux_indices]
    def _public_output_debug_context(self, public_indices, reducer_aux_indices=None) -> str:
        if reducer_aux_indices is None:
            reducer_aux_indices = self._reducer_aux_indices()
        return (
            f"public_indices={list(public_indices)}, "
            f"reducer_auxiliary_indices={sorted(reducer_aux_indices)}, "
            f"self._forward_state.reducer_input_indices={self._forward_state.reducer_input_indices}"
        )
    def _validate_public_output_indices(self, public_indices) -> None:
        reducer_aux_indices = self._reducer_aux_indices()
        leaked_aux_indices = sorted(set(public_indices) & reducer_aux_indices)
        if leaked_aux_indices:
            raise RuntimeError(
                "Public output indices include reducer auxiliary indices; "
                f"leaked_auxiliary_indices={leaked_aux_indices}; "
                f"{self._public_output_debug_context(public_indices, reducer_aux_indices)}"
            )
    def _validate_public_forward_outputs(self, outputs, public_indices) -> None:
        context = self._public_output_debug_context(public_indices)
        for idx in public_indices:
            output = outputs[idx]
            if output is None:
                raise RuntimeError(f"Public output head {idx} was not populated during streaming forward; {context}")
            if getattr(self, "debug_forward_sentinel_check", False) and torch.all(output == 999):
                raise RuntimeError(
                    f"Public output head {idx} still contains only the unstitched sentinel value 999; {context}"
                )
    _count_tensors_in_spec = staticmethod(_count_tensors_in_spec)
    def _validate_reducer_head_map_resolved(self):
        if not self._streaming_reducers:
            return

        resolved_reducers = set(self._forward_state.reducer_head_map.values())
        unresolved = [reducer for reducer in self._streaming_reducers if reducer not in resolved_reducers]
        if unresolved:
            raise RuntimeError(
                "Reducer head mapping incomplete after forward tile sampling: "
                f"resolved={len(resolved_reducers)}, expected={len(self._streaming_reducers)}"
            )
    def _validate_reducer_lifecycle_for_backward(self):
        if not self._streaming_reducers:
            return
        if not self._forward_state.reducer_head_map:
            raise RuntimeError(
                "Reducer backward replay requires prior streaming forward pass to resolve reducer heads."
            )
    def _resolve_reducer_head_map(self, flat_outputs):
        # Invariant: reducer-head resolution happens once per forward stream and remains stable
        # for the paired backward replay traversal.
        if self._forward_state.reducer_head_map or not self._streaming_reducers:
            return

        output_id_to_index = {}
        for idx, tensor in enumerate(flat_outputs):
            output_id_to_index.setdefault(id(tensor), idx)
        for reducer in self._streaming_reducers:
            reducer_inputs = getattr(reducer, "_last_inputs", None)
            if reducer_inputs is not None:
                if not isinstance(reducer_inputs, (tuple, list)):
                    raise RuntimeError(
                        f"Reducer {type(reducer).__name__} _last_inputs must be tuple/list, got {type(reducer_inputs)}"
                    )
                input_indices = []
                for input_pos, inp in enumerate(reducer_inputs):
                    idx = output_id_to_index.get(id(inp))
                    if idx is None:
                        raise RuntimeError(
                            f"Reducer {type(reducer).__name__} input {input_pos} is not present in flattened outputs; cannot resolve reducer head inputs."
                        )
                    input_indices.append(idx)
                output_index = output_id_to_index.get(id(reducer._last_output))
                if output_index is None:
                    raise RuntimeError(f"Reducer {type(reducer).__name__} output is not present in flattened outputs.")
                self._forward_state.reducer_head_map[output_index] = reducer
                self._forward_state.reducer_input_indices[output_index] = tuple(input_indices)
                continue

            if reducer._last_output is None:
                continue
            output_index = output_id_to_index.get(id(reducer._last_output))
            if output_index is not None:
                self._forward_state.reducer_head_map[output_index] = reducer
                self._forward_state.reducer_input_indices[output_index] = (output_index,)
    def _prepare_forward_outputs(self, image, output_heights, output_widths, result_device):
        outputs = [None] * len(self.geometry.tile_output_shapes)

        def allocate_non_reducer_outputs():
            aux_indices = self._reducer_aux_indices()
            for idx in range(len(self.geometry.tile_output_shapes)):
                if idx in self._forward_state.reducer_head_map:
                    continue
                if idx in aux_indices:
                    continue
                if outputs[idx] is not None:
                    continue
                outputs[idx] = torch.empty(
                    (
                        image.shape[0],
                        self.geometry.tile_output_shapes[idx][1],
                        output_heights[idx],
                        output_widths[idx],
                    ),
                    dtype=self.dtype,
                    device=result_device,
                ).fill_(999)

        return outputs, allocate_non_reducer_outputs
    def _run_forward_tile(self, image, input_y, input_x, tile_height, tile_width):
        tile = image[:, :, input_y : input_y + tile_height, input_x : input_x + tile_width]

        if not self.copy_to_gpu:
            tile = tile.to(self.device, non_blocking=True)

        if self.should_normalize:
            tile = self._normalize_on_gpu(tile)

        sides = Sides(
            input_x == 0,
            input_y == 0,
            input_x + tile_width >= image.shape[W_DIM],
            input_y + tile_height >= image.shape[H_DIM],
        )
        input_loc = Box(input_y, tile_height, input_x, tile_width, sides)
        for mod in self.stream_module.modules():
            if _is_backward_streaming_module(mod):
                mod.input_loc = input_loc

        tile_output = self.stream_module(tile)
        tile_outputs, _ = self._flatten_output_structure(tile_output)
        return tile, tile_outputs
    def _stitch_non_reducer_output(self, outputs, idx, trimmed_output, output_loc):
        from .image_tile_plan import ImageTilePlan
        placement = ImageTilePlan.clipped_placement(
            int(output_loc.y), int(output_loc.x), *trimmed_output.shape[-2:],
            *outputs[idx].shape[-2:],
        )
        if placement is None:
            return
        source, destination = placement
        outputs[idx][..., destination[0], destination[1]] = trimmed_output[..., source[0], source[1]]
    def _build_head_output_window(
        self,
        head_idx,
        tile_input_y,
        tile_input_x,
        sides,
        output_heights,
        output_widths,
        head_grad,
    ):
        from .image_tile_plan import ImageTilePlan
        is_reducer_head = head_idx in self._forward_state.reducer_head_map
        output_shape = ((output_heights[head_idx], output_widths[head_idx])
                        if is_reducer_head else head_grad.shape[-2:])
        y, x = ImageTilePlan.head_output_window(tile_input_y, tile_input_x,
                                  self.geometry.output_stride_per_output[head_idx],
                                  self.geometry.tile_output_shapes[head_idx], sides, output_shape)
        return y, x, is_reducer_head
    def _slice_non_reducer_gradient(self, head_grad, head_output_y, head_output_x, head_tile_height, head_tile_width):
        return head_grad[
            :,
            :,
            head_output_y : head_output_y + head_tile_height,
            head_output_x : head_output_x + head_tile_width,
        ]
    def _build_reducer_gradient(self, head_grad):
        gradient = head_grad.to(self.device, non_blocking=True)
        if gradient.shape[H_DIM] != 1 or gradient.shape[W_DIM] != 1:
            raise ValueError(f"Reducer-backed head expects gradient of shape N,C,1,1, got {tuple(gradient.shape)}")
        return gradient
    def _trim_head_output(self, head_output, head_lost):
        return head_output[
            :,
            :,
            head_lost.top : head_output.shape[H_DIM] - head_lost.bottom,
            head_lost.left : head_output.shape[W_DIM] - head_lost.right,
        ]
    def _build_stitched_tile_output(self, head_idx, head_output, tile_input_y, tile_input_x, sides):
        head_lost = self._get_tile_lost_for_sides(sides, self.geometry.tile_output_lost_all[head_idx])
        head_stride = self.geometry.output_stride_per_output[head_idx]
        head_output_y = tile_input_y // int(head_stride[1])
        head_output_x = tile_input_x // int(head_stride[2])
        output_loc = Box(head_output_y + head_lost.top, -1, head_output_x + head_lost.left, -1, sides)
        trimmed_output = self._trim_head_output(head_output, head_lost)
        return head_lost, output_loc, trimmed_output
    def _align_reducer_input_tiles(
        self,
        *,
        head_idx,
        tile_outputs,
        ordered_indices,
        tile_input_y,
        tile_input_x,
        sides,
    ):
        if not ordered_indices or ordered_indices[0] != head_idx:
            raise RuntimeError(f"Reducer head {head_idx} input index order mismatch: indices={ordered_indices}")

        positioned_input_tiles = []
        previous_idx = -1
        for reducer_input_idx in ordered_indices:
            if reducer_input_idx <= previous_idx or reducer_input_idx >= len(tile_outputs):
                raise RuntimeError(
                    f"Reducer head {head_idx} input index order mismatch: "
                    f"indices={ordered_indices} over outputs={len(tile_outputs)}"
                )
            previous_idx = reducer_input_idx
            _, input_loc, input_trimmed = self._build_stitched_tile_output(
                head_idx=reducer_input_idx,
                head_output=tile_outputs[reducer_input_idx],
                tile_input_y=tile_input_y,
                tile_input_x=tile_input_x,
                sides=sides,
            )
            if input_trimmed.ndim != 4:
                raise RuntimeError(
                    f"Reducer head {head_idx} tile input {reducer_input_idx} must be NCHW, "
                    f"got {tuple(input_trimmed.shape)}"
                )
            positioned_input_tiles.append((reducer_input_idx, input_loc, input_trimmed))

        common_y0 = max(int(loc.y) for _, loc, _ in positioned_input_tiles)
        common_x0 = max(int(loc.x) for _, loc, _ in positioned_input_tiles)
        common_y1 = min(int(loc.y) + int(tensor.shape[H_DIM]) for _, loc, tensor in positioned_input_tiles)
        common_x1 = min(int(loc.x) + int(tensor.shape[W_DIM]) for _, loc, tensor in positioned_input_tiles)
        if common_y1 <= common_y0 or common_x1 <= common_x0:
            boxes = [
                (
                    idx,
                    int(loc.y),
                    int(loc.y) + int(tensor.shape[H_DIM]),
                    int(loc.x),
                    int(loc.x) + int(tensor.shape[W_DIM]),
                )
                for idx, loc, tensor in positioned_input_tiles
            ]
            raise RuntimeError(f"Reducer head {head_idx} inputs have no common valid intersection: boxes={boxes}")

        aligned_input_tiles = []
        ref_batch = None
        common_h = common_y1 - common_y0
        common_w = common_x1 - common_x0
        for input_pos, (reducer_input_idx, input_loc, input_trimmed) in enumerate(positioned_input_tiles):
            if ref_batch is None:
                ref_batch = input_trimmed.shape[B_DIM]
            elif input_trimmed.shape[B_DIM] != ref_batch:
                raise RuntimeError(
                    f"Reducer head {head_idx} tile input batch mismatch at position {input_pos}: "
                    f"expected N={ref_batch}, got shape={tuple(input_trimmed.shape)}"
                )
            src_y0 = common_y0 - int(input_loc.y)
            src_y1 = src_y0 + common_h
            src_x0 = common_x0 - int(input_loc.x)
            src_x1 = src_x0 + common_w
            cropped = input_trimmed[:, :, src_y0:src_y1, src_x0:src_x1]
            if cropped.shape[H_DIM] != common_h or cropped.shape[W_DIM] != common_w:
                raise RuntimeError(
                    f"Reducer head {head_idx} common crop failed for input {reducer_input_idx}: "
                    f"crop={tuple(cropped.shape)} expected spatial=({common_h}, {common_w})"
                )
            aligned_input_tiles.append(cropped)

        common_loc = Box(common_y0, -1, common_x0, -1, sides)
        return aligned_input_tiles, common_loc, (common_y0, common_y1, common_x0, common_x1)
    def _accumulate_reducer_forward_tile(
        self,
        head_idx,
        valid_input_tiles,
        dst_box,
        tile_input_y,
        tile_input_x,
        sides,
        user_mask,
    ):
        if not isinstance(valid_input_tiles, (tuple, list)) or len(valid_input_tiles) == 0:
            raise RuntimeError(
                f"Reducer head {head_idx} expects non-empty tuple/list of input tiles, got {type(valid_input_tiles)}"
            )
        ref = valid_input_tiles[0]
        for i, t in enumerate(valid_input_tiles):
            if t.ndim != 4:
                raise RuntimeError(f"Reducer head {head_idx} tile input {i} must be NCHW, got {tuple(t.shape)}")
            if t.shape[0] != ref.shape[0] or t.shape[H_DIM] != ref.shape[H_DIM] or t.shape[W_DIM] != ref.shape[W_DIM]:
                raise RuntimeError(
                    f"Reducer head {head_idx} tile input spatial mismatch after common crop: "
                    f"input0={tuple(ref.shape)} input{i}={tuple(t.shape)}; expected same [N,*,H,W]."
                )
        dst_y0, dst_y1, dst_x0, dst_x1 = (int(v) for v in dst_box)
        reducer_input_tiles = valid_input_tiles[0] if len(valid_input_tiles) == 1 else tuple(valid_input_tiles)
        reducer_domain_mask = self._get_prepared_reducer_domain_mask(head_idx)
        tile_mask = self._slice_reducer_mask(
            reducer_domain_mask,
            dst_y0,
            dst_y1,
            dst_x0,
            dst_x1,
            context=f"forward reducer head {head_idx}",
            expected_shape=(ref.shape[H_DIM], ref.shape[W_DIM]),
        )
        self._forward_state.reducer_head_map[head_idx].accumulate_stream_tile(
            trimmed_output=reducer_input_tiles,
            tile_y=int(tile_input_y),
            tile_x=int(tile_input_x),
            sides=sides,
            dst_box=(dst_y0, dst_y1, dst_x0, dst_x1),
            user_mask=tile_mask,
        )
    def _stitch_forward_outputs(self, outputs, tile_outputs, tile_input_y, tile_input_x, sides, user_mask):
        reducer_aux_indices = self._reducer_aux_indices()
        for head_idx, head_output in enumerate(tile_outputs):
            if head_idx in reducer_aux_indices:
                continue
            _, output_loc, trimmed_output = self._build_stitched_tile_output(
                head_idx=head_idx,
                head_output=head_output,
                tile_input_y=tile_input_y,
                tile_input_x=tile_input_x,
                sides=sides,
            )

            if head_idx in self._forward_state.reducer_head_map:
                expected_indices = self._forward_state.reducer_input_indices.get(head_idx, (head_idx,))
                if expected_indices[0] != head_idx:
                    continue
                (
                    reducer_input_tiles,
                    _common_loc,
                    common_dst_box,
                ) = self._align_reducer_input_tiles(
                    head_idx=head_idx,
                    tile_outputs=tile_outputs,
                    ordered_indices=expected_indices,
                    tile_input_y=tile_input_y,
                    tile_input_x=tile_input_x,
                    sides=sides,
                )
                self._accumulate_reducer_forward_tile(
                    head_idx=head_idx,
                    valid_input_tiles=reducer_input_tiles,
                    dst_box=common_dst_box,
                    tile_input_y=tile_input_y,
                    tile_input_x=tile_input_x,
                    sides=sides,
                    user_mask=user_mask,
                )
                continue

            self._stitch_non_reducer_output(outputs, head_idx, trimmed_output, output_loc)
