"""Resolve model output heads and stitch their spatial tiles.

Reducer adapters expose spatial inputs during replay. This module maps those
internal outputs to public heads, prepares masks in each head's coordinate
domain, and supplies shared crop and placement operations for both passes.
"""

from lightstream.core.geometry import _new_value_indices, claim_output_region
from lightstream.core.outputs import _count_tensors_in_spec, _flatten_output_structure, _unflatten_output_structure


from ._shared import (B_DIM, Box, H_DIM, MappingProxyType, Sides, W_DIM, _is_backward_streaming_module, torch)

_MASK_RESIZE_ROWS_PER_CHUNK = 4096

def _resize_nearest_bool_mask(
    mask: torch.Tensor,
    output_height: int,
    output_width: int,
    rows_per_chunk: int = _MASK_RESIZE_ROWS_PER_CHUNK,
) -> torch.Tensor:
    """Resize a normalized 2D bool mask using PyTorch's legacy nearest mapping.

    ``interpolate(mode="nearest")`` selects source coordinate
    ``floor(target_coordinate * source_size / target_size)``.  Coordinates are
    always calculated in the complete output domain; chunking only limits the
    number of output rows materialized by each advanced-indexing operation.
    """
    if mask.ndim < 2 or mask.dtype != torch.bool:
        raise ValueError("mask must be a boolean tensor with spatial dimensions")
    output_height, output_width = int(output_height), int(output_width)
    rows_per_chunk = int(rows_per_chunk)
    if output_height <= 0 or output_width <= 0:
        raise ValueError("output_height and output_width must be positive")
    if rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be positive")

    source_height, source_width = mask.shape[-2:]
    if source_height == 0 or source_width == 0:
        raise ValueError("source mask dimensions must be positive")
    if (source_height, source_width) == (output_height, output_width):
        return mask

    # Integer arithmetic is both exact and identical to interpolate's legacy
    # nearest-neighbour coordinate transformation (not ``nearest-exact``).
    target_columns = torch.arange(output_width, device=mask.device)
    source_columns = torch.div(target_columns * source_width, output_width, rounding_mode="floor")
    resized = torch.empty((*mask.shape[:-2], output_height, output_width), dtype=torch.bool, device=mask.device)
    for start in range(0, output_height, rows_per_chunk):
        end = min(start + rows_per_chunk, output_height)
        target_rows = torch.arange(start, end, device=mask.device)
        source_rows = torch.div(target_rows * source_height, output_height, rounding_mode="floor")
        resized[..., start:end, :] = mask[..., source_rows[:, None], source_columns[None, :]]
    return resized



def _normalize_reducer_mask(mask: torch.Tensor | None, image: torch.Tensor) -> torch.Tensor | None:
    """Normalize a reducer mask while retaining each sample's domain.

    Parameters
    ----------
    mask : torch.Tensor or None
        Shared H,W mask, per-sample N,H,W mask, or N,C,H,W mask.
    image : torch.Tensor
        NCHW image providing the expected batch size.

    Returns
    -------
    torch.Tensor or None
        Boolean H,W mask or N,1,H,W mask; None remains None.

    Raises
    ------
    ValueError
        If the rank is unsupported or the batch dimension differs from image.
    """
    if mask is None:
        return None
    if mask.ndim == 2:
        return mask.to(dtype=torch.bool)
    if mask.ndim == 3:
        if mask.shape[0] != image.shape[0]:
            raise ValueError(
                f"3D mask shape {tuple(mask.shape)} must be [N,H,W] with N={image.shape[0]}; "
                "H/W must align with the reducer/reduced feature spatial domain."
            )
        return mask.to(dtype=torch.bool).unsqueeze(1)
    if mask.ndim == 4:
        if mask.shape[0] != image.shape[0]:
            raise ValueError(
                f"4D mask shape {tuple(mask.shape)} must be [N,C,H,W] with N={image.shape[0]}; "
                "H/W must align with the reducer/reduced feature spatial domain."
            )
        return mask.to(dtype=torch.bool).any(dim=1, keepdim=True)
    raise ValueError(f"mask must be 2D [H,W], 3D [N,H,W], or 4D [N,C,H,W], got shape={tuple(mask.shape)}")


def _slice_reducer_mask(
    mask: torch.Tensor | None,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    context: str,
    expected_shape: tuple[int, int],
) -> torch.Tensor | None:
    """Extract the mask region corresponding to a tile and output window.

    Parameters
    ----------
    mask : torch.Tensor or None
        Optional spatial mask selecting the reducer domain.
    y0 : int
        Inclusive vertical boundary.
    y1 : int
        Exclusive vertical boundary.
    x0 : int
        Inclusive horizontal boundary.
    x1 : int
        Exclusive horizontal boundary.
    context : str
        Description included in validation diagnostics.
    expected_shape : tuple of int
        Expected height and width of the sliced region.

    Returns
    -------
    torch.Tensor or None
        View of the requested spatial region, or None for an absent mask.

    Raises
    ------
    ValueError
        If the region is outside the mask or does not match expected_shape.
    """
    if mask is None:
        return None

    y0, y1, x0, x1 = int(y0), int(y1), int(x0), int(x1)
    mask_h, mask_w = int(mask.shape[-2]), int(mask.shape[-1])
    if y0 < 0 or x0 < 0 or y1 > mask_h or x1 > mask_w or y1 < y0 or x1 < x0:
        raise ValueError(
            f"Reducer mask slice {context} ({y0}:{y1}, {x0}:{x1}) is outside mask bounds "
            f"{tuple(mask.shape[-2:])}. The mask must align with the reducer/reduced feature spatial domain, "
            "not necessarily the original input image."
        )

    sliced = mask[..., y0:y1, x0:x1]
    if tuple(sliced.shape[-2:]) != tuple(expected_shape):
        raise ValueError(
            f"Reducer mask slice {context} produced shape {tuple(sliced.shape)}, expected {tuple(expected_shape)}. "
            "The mask must align with the reducer/reduced feature spatial domain, not necessarily the original input image."
        )
    return sliced


class ModelOutputsMixin:
    """Map flattened outputs to public heads and assemble per-head results.

    Notes
    -----
    Head geometry belongs to the engine. Reducer mappings, prepared masks, and
    output buffers are tied to the active forward traversal and its backward
    replay.
    """
    _normalize_reducer_mask = staticmethod(_normalize_reducer_mask)
    def _prepare_reducer_domain_mask(
        self,
        mask: torch.Tensor | None,
        head_idx: int,
        reducer: object,
        output_height: int,
        output_width: int,
    ) -> torch.Tensor | None:
        """Normalize the user mask into one reducer's full output grid.

        Parameters
        ----------
        mask : torch.Tensor or None
            User mask with spatial dimensions in the image or reducer domain.
        head_idx : int
            Flattened reducer head index used in validation errors.
        reducer : ReducerAdapter
            Adapter supplying the mask resize policy.
        output_height, output_width : int
            Full reducer-domain dimensions, in output pixels.

        Returns
        -------
        torch.Tensor or None
            Boolean mask on the engine device. A shared mask retains shape
            (output_height, output_width), and batched masks have shape
            (N, 1, output_height, output_width). None indicates no mask.

        Notes
        -----
        Caches the normalized mask for the active image. Nearest-neighbor resizing
        requires explicit opt-in on the reducer.
        """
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
        """Retrieve or prepare the full mask for a resolved reducer head.

        Parameters
        ----------
        head_idx : int
            Flattened index already present in the active reducer head map.

        Returns
        -------
        torch.Tensor or None
            Boolean mask on the engine device, or None when no mask is active.

        Notes
        -----
        Shares the cached result with other heads that have the same domain size
        and resize policy.
        """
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
        """Return immutable spatial strides in flattened statistics-output order.

        Returns
        -------
        tuple of tuple of int
            Ordered (height, width) stride pairs in input pixels.
        """
        return tuple(tuple(int(value) for value in stride[-2:]) for stride in self.geometry.output_stride_per_output)
    @property
    def required_input_alignment(self):
        """Return the spatial lattice required by internal downsampling layers.

        Returns
        -------
        tuple of int
            Required height and width multiples in input pixels.
        """
        return self.geometry.required_input_alignment
    @property
    def output_metadata(self):
        """Return immutable diagnostics for the flattened statistics outputs.

        Returns
        -------
        tuple of mapping
            One entry per statistics output, with its path, spatial stride, and
            measured tile shape.
        """
        return self.geometry.output_metadata
    @property
    def named_output_strides(self):
        """Associate stable output paths with their spatial strides.

        Returns
        -------
        mapping
            Immutable mapping from paths to (height, width) stride pairs.
        """
        return MappingProxyType(
            {metadata["path"]: metadata["stride"] for metadata in self.geometry.output_metadata}
        )
    _unflatten_output_structure = staticmethod(_unflatten_output_structure)
    def _reducer_aux_indices(self) -> set[int]:
        """Find output slots used as secondary inputs to active reducer heads.

        Returns
        -------
        set of int
            Flattened indices reserved for reducer payloads.
        """
        aux_indices = set()
        for reducer_head, indices in self._forward_state.reducer_input_indices.items():
            if reducer_head in self._forward_state.reducer_head_map:
                aux_indices.update(indices[1:])
        return aux_indices
    def _public_output_indices(self) -> list[int]:
        """Find the public outputs in their flattened order.

        Returns
        -------
        list of int
            Measured output indices with reducer auxiliary slots excluded.
        """
        reducer_aux_indices = self._reducer_aux_indices()
        return [idx for idx in range(len(self.geometry.tile_output_shapes)) if idx not in reducer_aux_indices]
    def _public_output_debug_context(self, public_indices, reducer_aux_indices=None) -> str:
        """Format output-index details for stitching validation errors.

        Parameters
        ----------
        public_indices : iterable of int
            Flattened indices treated as public heads.
        reducer_aux_indices : iterable of int, optional
            Flattened auxiliary indices. Defaults to the active reducer mapping.

        Returns
        -------
        str
            Public and auxiliary indices plus each reducer's input indices.
        """
        if reducer_aux_indices is None:
            reducer_aux_indices = self._reducer_aux_indices()
        return (
            f"public_indices={list(public_indices)}, "
            f"reducer_auxiliary_indices={sorted(reducer_aux_indices)}, "
            f"self._forward_state.reducer_input_indices={self._forward_state.reducer_input_indices}"
        )
    def _validate_public_output_indices(self, public_indices) -> None:
        """Reject auxiliary reducer inputs that appear in the public output list.

        Parameters
        ----------
        public_indices : iterable of int
            Flattened indices selected for reconstruction.

        Raises
        ------
        RuntimeError
            If a selected index is also a secondary reducer input.
        """
        reducer_aux_indices = self._reducer_aux_indices()
        leaked_aux_indices = sorted(set(public_indices) & reducer_aux_indices)
        if leaked_aux_indices:
            raise RuntimeError(
                "Public output indices include reducer auxiliary indices; "
                f"leaked_auxiliary_indices={leaked_aux_indices}; "
                f"{self._public_output_debug_context(public_indices, reducer_aux_indices)}"
            )
    def _validate_public_forward_outputs(self, outputs, public_indices) -> None:
        """Verify that every public output was populated during forward.

        Parameters
        ----------
        outputs : sequence of torch.Tensor or None
            Stitching buffers in flattened statistics-output order.
        public_indices : iterable of int
            Flattened public head indices to check.

        Raises
        ------
        RuntimeError
            If a public buffer is missing, or sentinel checks are enabled and the
            buffer contains only the allocation sentinel.
        """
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
        """Verify that tile sampling resolved every installed reducer adapter.

        Raises
        ------
        RuntimeError
            If an installed reducer is absent from the active run's head map.
        """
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
        """Require an established reducer mapping before replay.

        Raises
        ------
        RuntimeError
            If reducers are installed but no preceding forward resolved their heads.
        """
        if not self._streaming_reducers:
            return
        if not self._forward_state.reducer_head_map:
            raise RuntimeError(
                "Reducer backward replay requires prior streaming forward pass to resolve reducer heads."
            )
    def _resolve_reducer_head_map(self, flat_outputs):
        # Invariant: reducer-head resolution happens once per forward stream and remains stable
        # for the paired backward replay traversal.
        """Associate reducer adapters and their inputs with flattened tensor slots.

        Parameters
        ----------
        flat_outputs : sequence of torch.Tensor
            Outputs from the first sampled tile in statistics-output order.
            Identity matches adapter inputs and outputs to slots.

        Notes
        -----
        Populates the current run's head map and input indices once. Backward
        reuses that mapping to replay each adapter's inputs in the recorded order.
        """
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
        """Prepare the flattened output slots and defer spatial buffer allocation.

        Parameters
        ----------
        image : torch.Tensor
            NCHW image supplying the batch size.
        output_heights, output_widths : sequence of int
            Full spatial dimensions for each measured head.
        result_device : torch.device
            Destination device for stitched buffers.

        Returns
        -------
        list of torch.Tensor or None
            Mutable slots indexed by flattened statistics output.
        callable
            Allocator to invoke after reducer head discovery so it can exclude
            reducer-backed and auxiliary slots.
        """
        self._forward_state.dense_claimed_boxes = {}
        outputs = [None] * len(self.geometry.tile_output_shapes)

        def allocate_non_reducer_outputs():
            """Allocate missing spatial head buffers after reducer discovery.

            Notes
            -----
            Mutates the captured output list in place. Each buffer is NCHW and
            starts filled with the sentinel value used by optional stitch checks.
            """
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
        """Run the model on one NCHW tile.

        Parameters
        ----------
        image : torch.Tensor
            Full NCHW streaming image.
        input_y, input_x : int
            Tile origin in full input pixels.
        tile_height, tile_width : int
            Requested tile extent in input pixels.

        Returns
        -------
        torch.Tensor
            Input tile after optional device transfer and normalization.
        list of torch.Tensor
            Flattened raw tile outputs.

        Notes
        -----
        Updates streaming layers with the tile location and image boundary flags
        before calling the model.
        """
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
        """Place a valid tile crop in its full spatial output buffer.

        Parameters
        ----------
        outputs : sequence of torch.Tensor
            Flattened output buffers. Writes in place to the selected buffer.
        idx : int
            Flattened head index.
        trimmed_output : torch.Tensor
            Valid NCHW tile crop.
        output_loc : Box
            Top-left placement in full head output pixels. Clips source and
            destination slices to the output's spatial bounds.
        """
        from .image_tile_plan import ImageTilePlan
        placement = ImageTilePlan.clipped_placement(
            int(output_loc.y), int(output_loc.x), *trimmed_output.shape[-2:],
            *outputs[idx].shape[-2:],
        )
        if placement is None:
            return
        source, destination = placement
        y_slice, x_slice = destination
        tile = trimmed_output[..., source[0], source[1]]
        cursor = self._forward_state.dense_claimed_boxes.get(idx, Box(0, 0, 0, 0, None))
        location = Box(y_slice.start, 0, x_slice.start, 0, output_loc.sides)
        owned, cursor = _new_value_indices(tile.shape, location, cursor)
        self._forward_state.dense_claimed_boxes[idx] = cursor
        # Both the cursor and these offsets are in clipped head-output pixels.
        if owned.height <= 0 or owned.width <= 0:
            return
        source_y = slice(owned.y, owned.y + owned.height)
        source_x = slice(owned.x, owned.x + owned.width)
        target_y = slice(y_slice.start + owned.y, y_slice.start + owned.y + owned.height)
        target_x = slice(x_slice.start + owned.x, x_slice.start + owned.x + owned.width)
        outputs[idx][..., target_y, target_x] = tile[..., source_y, source_x]
    def _build_head_output_window(
        self,
        head_idx,
        tile_input_y,
        tile_input_x,
        sides,
        output_heights,
        output_widths,
        head_grad,
        tile_output_shape=None,
    ):
        """Find the output-grid origin for a tile during gradient replay.

        Parameters
        ----------
        head_idx : int
            Flattened statistics head index.
        tile_input_y, tile_input_x : int
            Tile origin in full input pixels.
        sides : Sides
            Flags indicating the image boundaries touched by the input tile.
        output_heights, output_widths : sequence of int
            Full head dimensions for resolving reducer spatial domains.
        head_grad : torch.Tensor
            User gradient. Its spatial shape defines the domain of a spatial head.
        tile_output_shape : sequence of int, optional
            Actual replayed output shape. When supplied, use the same input-origin
            mapping as forward; otherwise retain nominal edge snapping.

        Returns
        -------
        int, int, bool
            Output-grid origin (y, x) and whether the head is reducer-backed.
        """
        from .image_tile_plan import ImageTilePlan
        is_reducer_head = head_idx in self._forward_state.reducer_head_map
        output_shape = ((output_heights[head_idx], output_widths[head_idx])
                        if is_reducer_head else head_grad.shape[-2:])
        stride = self.geometry.output_stride_per_output[head_idx]
        if tile_output_shape is None:
            # Preserve the historical nominal-size entry point for temporary callers.
            y, x = ImageTilePlan.head_output_window(
                tile_input_y, tile_input_x, stride,
                self.geometry.tile_output_shapes[head_idx], sides, output_shape,
            )
        else:
            # Match forward placement: origins are floor-divided input pixels.
            # The replayed extent may be smaller than the planned tile at an edge.
            y = tile_input_y // int(stride[-2])
            x = tile_input_x // int(stride[-1])
        return y, x, is_reducer_head
    def _slice_non_reducer_gradient(self, head_grad, head_output_y, head_output_x, head_tile_height, head_tile_width):
        """Select the replay window of a full spatial gradient.

        Parameters
        ----------
        head_grad : torch.Tensor
            NCHW gradient for the full public spatial head.
        head_output_y, head_output_x : int
            Window origin in full head output pixels.
        head_tile_height, head_tile_width : int
            Requested window extent in head output pixels.

        Returns
        -------
        torch.Tensor
            NCHW slice retaining the batch and channel axes.
        """
        return head_grad[
            :,
            :,
            head_output_y : head_output_y + head_tile_height,
            head_output_x : head_output_x + head_tile_width,
        ]
    def _build_reducer_gradient(self, head_grad):
        """Move the gradient of a pooled head to the engine device.

        Parameters
        ----------
        head_grad : torch.Tensor
            Gradient of the reducer result, with shape (N, C, 1, 1).

        Returns
        -------
        torch.Tensor
            The pooled gradient on the engine device.

        Raises
        ------
        ValueError
            If either spatial dimension is greater or smaller than one.
        """
        gradient = head_grad.to(self.device, non_blocking=True)
        if gradient.shape[H_DIM] != 1 or gradient.shape[W_DIM] != 1:
            raise ValueError(f"Reducer-backed head expects gradient of shape N,C,1,1, got {tuple(gradient.shape)}")
        return gradient
    def _trim_head_output(self, head_output, head_lost):
        """Crop halo positions from a raw spatial tile output.

        Parameters
        ----------
        head_output : torch.Tensor
            Raw NCHW head output for one tile.
        head_lost : Lost
            Border widths along the four sides, in head output pixels.

        Returns
        -------
        torch.Tensor
            NCHW view of the valid spatial region.
        """
        return head_output[
            :,
            :,
            head_lost.top : head_output.shape[H_DIM] - head_lost.bottom,
            head_lost.left : head_output.shape[W_DIM] - head_lost.right,
        ]
    def _build_stitched_tile_output(self, head_idx, head_output, tile_input_y, tile_input_x, sides):
        """Calculate a tile's valid crop and its placement in the head domain.

        Parameters
        ----------
        head_idx : int
            Flattened head index used to select stride and border geometry.
        head_output : torch.Tensor
            Raw NCHW head output for the tile.
        tile_input_y, tile_input_x : int
            Tile origin in full input pixels.
        sides : Sides
            Image boundaries touched by the input tile.

        Returns
        -------
        Lost, Box, torch.Tensor
            Effective border crop, top-left placement in full head output pixels,
            and NCHW view of the valid region.
        """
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
        """Crop ordered reducer inputs to their common valid output-grid region.

        Parameters
        ----------
        head_idx : int
            Flattened reducer head index, which must be the first input slot.
        tile_outputs : sequence of torch.Tensor
            Raw outputs for the current model tile.
        ordered_indices : sequence of int
            Strictly increasing flattened indices of the reducer inputs.
        tile_input_y, tile_input_x : int
            Tile origin in full input pixels.
        sides : Sides
            Flags identifying image boundaries touched by the tile.

        Returns
        -------
        list of torch.Tensor, Box, tuple of int
            NCHW views with shared batch and spatial dimensions, a placement box,
            and half-open bounds (y0, y1, x0, x1) in the full output domain.

        Raises
        ------
        RuntimeError
            If indices do not match the output order, inputs have incompatible
            shapes, or their valid spatial regions do not intersect.
        """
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
        """Send a valid spatial region and its mask to the active reducer.

        Parameters
        ----------
        head_idx : int
            Flattened reducer head index.
        valid_input_tiles : sequence of torch.Tensor
            Ordered NCHW crops with matching batch and spatial dimensions.
        dst_box : tuple of int
            Half-open (y0, y1, x0, x1) placement in the reducer output domain.
        tile_input_y, tile_input_x : int
            Tile origin in full input pixels.
        sides : Sides
            Image boundaries touched by the input tile.
        user_mask : torch.Tensor or None
            Mask threaded from the traversal; slices use the active run's prepared
            reducer-domain mask.

        Notes
        -----
        Mutates the adapter's run-bound accumulation state. The mask slice has
        the same spatial dimensions as the common crop.
        """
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
        """Assemble all public head contributions from a single model tile.

        Parameters
        ----------
        outputs : sequence of torch.Tensor or None
            Flattened buffers. Populated spatial buffers are updated in place.
        tile_outputs : sequence of torch.Tensor
            Raw flattened NCHW tile outputs, including reducer payloads.
        tile_input_y, tile_input_x : int
            Tile origin in full input pixels.
        sides : Sides
            Image boundaries touched by the input tile.
        user_mask : torch.Tensor or None
            Forward mask passed through to the reducer accumulation helper.

        Notes
        -----
        Each spatial head uses its own stride and border crop, and reducer heads
        accumulate the common crop of their ordered inputs in adapter run state.
        """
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
