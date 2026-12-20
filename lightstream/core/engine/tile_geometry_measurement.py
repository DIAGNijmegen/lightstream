"""Measure receptive support and derive aligned input tile positions.

A constant NCHW probe exposes unreliable borders in feature and gradient
tiles. Measured local strides and lost borders then constrain the step
between neighboring tile origins in full input pixels.
"""

from ._shared import (B_DIM, C_DIM, H_DIM, Lost, MappingProxyType, NeighborhoodAttention2D, StreamingConv2d, StreamingMerge, StreamingUpsample2d, W_DIM, _is_spatial_preserving_pointwise_module, _triple, logger, math, np, torch)


def _grid_changing_transforms(transforms):
    """Drop windows that preserve both the feature extent and sampling grid."""
    if transforms is None:
        return None
    changing = []
    for transform in transforms:
        kernel = transform["kernel_size"]
        dilation = transform["dilation"]
        padding = transform["padding"]
        centered = all(2 * p == d * (k - 1) for k, d, p in zip(kernel, dilation, padding))
        if transform["stride"] != (1, 1) or not centered:
            changing.append(transform)
    return changing


class TileGeometryMeasurementMixin:
    """Provide the engine's setup probe and image-independent tiling geometry.

    Notes
    -----
    Temporary statistics hooks record layer geometry during the forward and
    backward probes. Tiling helpers use those saved measurements after model
    restoration and streaming-layer installation.
    """
    def _add_hooks_for_statistics(self):
        """Attach the temporary forward and backward measurement hooks.

        Notes
        -----
        Registers for the engine's supported spatial and pointwise layers and
        stores removable handles on the engine. Configuration removes the
        handles before running the public output probe.
        """
        self._add_hooks(
            forward_hook=self._forward_gather_statistics_hook,
            backward_hook=self._backward_gather_statistics_hook,
        )

    def _compute_internal_safe_input_step(self):
        """Bound the input tile step using forward and backward support losses.

        Returns
        -------
        tuple of int
            Maximum height and width steps in input pixels, each at least one.

        Notes
        -----
        Convolution and upsample losses live in their own grids. Upsampling
        forward loss is in its output grid and bilinear backward input loss is in
        its input grid. Both are converted to full input pixels before comparison
        with the global backward-safe span.
        """
        candidates_h = []
        candidates_w = []

        for mod in self.stream_module.modules():
            if isinstance(mod, StreamingConv2d):
                if not hasattr(mod, "grad_lost") or mod.grad_lost is None:
                    continue
                stride = torch.tensor(_triple(mod.stride))
                output_stride = mod.output_stride * stride
                step_h = self.tile_shape[H_DIM] - int(mod.grad_lost.top + mod.grad_lost.bottom) * int(output_stride[1])
                step_w = self.tile_shape[W_DIM] - int(mod.grad_lost.left + mod.grad_lost.right) * int(output_stride[2])
                if step_h > 0 and step_w > 0:
                    candidates_h.append(step_h)
                    candidates_w.append(step_w)
            elif isinstance(mod, StreamingUpsample2d):
                stats = self.geometry.module_stats.get(mod, {})
                forward_lost = stats.get("lost")
                backward_input_lost = stats.get(
                    "upsample_backward_input_lost",
                    getattr(mod, "upsample_backward_input_lost", None),
                )
                pre_upsample_output_stride = torch.as_tensor(
                    getattr(mod, "pre_upsample_output_stride", torch.tensor([1, 1, 1])),
                    dtype=torch.long,
                )
                post_upsample_output_stride = torch.as_tensor(
                    getattr(
                        mod,
                        "post_upsample_output_stride",
                        getattr(mod, "output_stride", torch.tensor([1, 1, 1])),
                    ),
                    dtype=torch.long,
                )

                upsample_candidates_h = []
                upsample_candidates_w = []
                if forward_lost is not None:
                    step_h = self.tile_shape[H_DIM] - int(forward_lost.top + forward_lost.bottom) * int(
                        post_upsample_output_stride[1]
                    )
                    step_w = self.tile_shape[W_DIM] - int(forward_lost.left + forward_lost.right) * int(
                        post_upsample_output_stride[2]
                    )
                    if step_h > 0 and step_w > 0:
                        candidates_h.append(step_h)
                        candidates_w.append(step_w)
                        upsample_candidates_h.append(step_h)
                        upsample_candidates_w.append(step_w)
                if backward_input_lost is not None:
                    step_h = self.tile_shape[H_DIM] - int(backward_input_lost.top + backward_input_lost.bottom) * int(
                        pre_upsample_output_stride[1]
                    )
                    step_w = self.tile_shape[W_DIM] - int(backward_input_lost.left + backward_input_lost.right) * int(
                        pre_upsample_output_stride[2]
                    )
                    if step_h > 0 and step_w > 0:
                        candidates_h.append(step_h)
                        candidates_w.append(step_w)
                        upsample_candidates_h.append(step_h)
                        upsample_candidates_w.append(step_w)
                if upsample_candidates_h and upsample_candidates_w:
                    logger.debug(
                        "Upsample safe tile step: %s",
                        {
                            "module": mod,
                            "forward_lost": forward_lost,
                            "backward_input_lost": backward_input_lost,
                            "pre_upsample_output_stride": pre_upsample_output_stride,
                            "post_upsample_output_stride": post_upsample_output_stride,
                            "safe_tile_step": (
                                min(upsample_candidates_h),
                                min(upsample_candidates_w),
                            ),
                        },
                    )

        # Fallback to global backward-safe span if per-layer stats are unavailable
        grad_safe_h = self.tile_shape[H_DIM] - self.geometry.tile_gradient_lost.top - self.geometry.tile_gradient_lost.bottom
        grad_safe_w = self.tile_shape[W_DIM] - self.geometry.tile_gradient_lost.left - self.geometry.tile_gradient_lost.right
        candidates_h.append(int(grad_safe_h))
        candidates_w.append(int(grad_safe_w))

        return max(1, min(candidates_h)), max(1, min(candidates_w))
    def _module_alignment_stats(self, module):
        """Get the upstream and local spatial strides for one internal layer.

        Parameters
        ----------
        module : torch.nn.Module
            Layer whose geometry or stride attributes are used for alignment.

        Returns
        -------
        torch.Tensor, torch.Tensor
            Upstream stride and module stride, both integer (1, height, width)
            vectors.
        """
        stats = self.geometry.module_stats.get(module, {})

        stride = stats.get("stride")
        if stride is None:
            stride = getattr(module, "stride", 1)
            if stride is None:
                stride = getattr(module, "kernel_size", 1)
        stride = torch.as_tensor(_triple(stride), dtype=torch.long)

        output_stride = stats.get("output_stride")
        if output_stride is None:
            output_stride = getattr(module, "output_stride", torch.tensor([1, 1, 1]))
        output_stride = torch.as_tensor(_triple(output_stride), dtype=torch.long)

        return output_stride, stride
    def _compute_internal_alignment(self):
        """Compute the common input lattice for internal downsampling layers.

        Returns
        -------
        tuple of int
            Least common multiples of effective height and width strides for
            downsampling convolutions and pools.

        Notes
        -----
        A head can be upsampled to stride one while earlier layers still require
        their sampling phase to be preserved across adjacent input tiles.
        """

        align_h = 1
        align_w = 1
        alignment_modules = (
            StreamingConv2d,
            torch.nn.Conv2d,
            torch.nn.MaxPool2d,
            torch.nn.AvgPool2d,
        )
        for module in self.stream_module.modules():
            if not isinstance(module, alignment_modules):
                continue

            output_stride, stride = self._module_alignment_stats(module)
            if int(stride[1]) <= 1 and int(stride[2]) <= 1:
                continue

            effective_h = int(output_stride[1]) * int(stride[1])
            effective_w = int(output_stride[2]) * int(stride[2])
            align_h = math.lcm(align_h, max(1, effective_h))
            align_w = math.lcm(align_w, max(1, effective_w))

        return align_h, align_w
    def _compute_multi_output_input_step(self, valid_output_heights, valid_output_widths, include_grad_safe=True):
        """Choose an input step compatible with all measured output heads.

        Parameters
        ----------
        valid_output_heights, valid_output_widths : sequence of int
            Per-head valid tile extents, in each head's output pixels.
        include_grad_safe : bool, optional
            Include the backward-safe input span alongside output coverage limits.

        Returns
        -------
        tuple of int
            Height and width steps in full input pixels, rounded to the joint
            output and internal stride lattice and bounded below by one lattice unit.
        """
        step_candidates_h = [
            valid_output_heights[idx] * int(self.geometry.output_stride_per_output[idx][1])
            for idx in range(len(self.geometry.tile_output_shapes))
        ]
        step_candidates_w = [
            valid_output_widths[idx] * int(self.geometry.output_stride_per_output[idx][2])
            for idx in range(len(self.geometry.tile_output_shapes))
        ]

        # Extra safety from backward statistics (input gradient valid region)
        if include_grad_safe:
            grad_safe_h, grad_safe_w = self._compute_internal_safe_input_step()
            step_candidates_h.append(int(grad_safe_h))
            step_candidates_w.append(int(grad_safe_w))

        align_h = 1
        align_w = 1
        for stride in self.geometry.output_stride_per_output:
            align_h = math.lcm(align_h, int(stride[1]))
            align_w = math.lcm(align_w, int(stride[2]))

        internal_align_h, internal_align_w = self._compute_internal_alignment()
        align_h = math.lcm(align_h, internal_align_h)
        align_w = math.lcm(align_w, internal_align_w)

        valid_input_height = max(align_h, (min(step_candidates_h) // align_h) * align_h)
        valid_input_width = max(align_w, (min(step_candidates_w) // align_w) * align_w)
        return valid_input_height, valid_input_width
    def _non_max_border_amount(self, tensor):
        # Sum over the channels, useful for networks that treat certain channels
        # different (e.g., DenseNet)
        """Measure the border outside the probe's near-maximum support.

        Parameters
        ----------
        tensor : torch.Tensor
            Spatial probe values. For NCHW input, sums channels and uses the
            first batch item.

        Returns
        -------
        Lost
            Top, left, bottom, and right widths outside the bounding box of
            near-maximum cells, in the tensor's own pixel grid.
        """
        if tensor.dim() > 3:
            tensor = torch.sum(tensor, dim=1)[0]
        tensor = tensor / tensor.max()  # normalize
        tensor = tensor > tensor.max() * (1 - self.eps)
        non_zero = tensor.nonzero(as_tuple=False)
        top, left = non_zero.min(dim=0)[0]
        # for bottom and right we need to substract -1: correct index 3 is actually the 4th pixel
        bottom, right = (
            torch.tensor([*tensor.size()], dtype=torch.long, device=self.device) - non_zero.max(dim=0)[0] - 1
        )
        return Lost(int(top), int(left), int(bottom), int(right))
    def _compute_valid_output_sizes(self):
        """Remove the measured border losses from each head's output tile extent.

        Returns
        -------
        list of int, list of int
            Valid heights and widths in flattened statistics-output order, each
            expressed in its head's own grid.
        """
        valid_output_heights = [
            self.geometry.tile_output_shapes[idx][H_DIM] - self.geometry.tile_output_lost_all[idx].top - self.geometry.tile_output_lost_all[idx].bottom
            for idx in range(len(self.geometry.tile_output_shapes))
        ]
        valid_output_widths = [
            self.geometry.tile_output_shapes[idx][W_DIM] - self.geometry.tile_output_lost_all[idx].left - self.geometry.tile_output_lost_all[idx].right
            for idx in range(len(self.geometry.tile_output_shapes))
        ]
        return valid_output_heights, valid_output_widths
    def _compute_full_output_sizes(self, image):
        """Infer the full spatial size of every measured output head.

        Parameters
        ----------
        image : torch.Tensor
            NCHW input supplying the full height and width.

        Returns
        -------
        list of int, list of int
            Full heights and widths in flattened statistics-output order.

        Notes
        -----
        Replays the captured padding, kernel, dilation, and stride sequence to
        retain each layer's phase. When size transforms are unavailable, uses
        the measured tile extent and the input-size delta at total output stride.
        """
        transforms_per_output = self.geometry.output_size_transforms_per_output
        output_heights = []
        output_widths = []
        for idx, tile_shape in enumerate(self.geometry.tile_output_shapes):
            transforms = (
                transforms_per_output[idx]
                if transforms_per_output is not None and idx < len(transforms_per_output)
                else None
            )
            if transforms is None:
                output_heights.append(
                    (image.shape[H_DIM] - self.tile_shape[H_DIM])
                    // int(self.geometry.output_stride_per_output[idx][1])
                    + tile_shape[H_DIM]
                )
                output_widths.append(
                    (image.shape[W_DIM] - self.tile_shape[W_DIM])
                    // int(self.geometry.output_stride_per_output[idx][2])
                    + tile_shape[W_DIM]
                )
                continue

            height, width = int(image.shape[H_DIM]), int(image.shape[W_DIM])
            for transform in transforms:
                if "scale_factor" in transform:
                    scale_h, scale_w = transform["scale_factor"]
                    height *= scale_h
                    width *= scale_w
                    continue
                kernel_h, kernel_w = transform["kernel_size"]
                dilation_h, dilation_w = transform["dilation"]
                padding_h, padding_w = transform["padding"]
                stride_h, stride_w = transform["stride"]
                height = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
                width = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
            output_heights.append(height)
            output_widths.append(width)
        return output_heights, output_widths
    def _compute_valid_input_step(self, valid_output_heights, valid_output_widths):
        """Choose a step between adjacent input tiles from measured support.

        Parameters
        ----------
        valid_output_heights, valid_output_widths : sequence of int
            Valid output-tile extents for each measured head, in head pixels.

        Returns
        -------
        tuple of int
            Height and width steps in input pixels, respecting backward support
            and the internal sampling lattice.
        """
        if len(self.geometry.tile_output_shapes) > 1:
            return self._compute_multi_output_input_step(
                valid_output_heights,
                valid_output_widths,
                include_grad_safe=True,
            )

        valid_input_height = max(
            1,
            valid_output_heights[0] * int(self.geometry.output_stride_per_output[0][1]),
        )
        valid_input_width = max(
            1,
            valid_output_widths[0] * int(self.geometry.output_stride_per_output[0][2]),
        )
        grad_safe_h, grad_safe_w = self._compute_internal_safe_input_step()
        valid_input_height = min(valid_input_height, int(grad_safe_h))
        valid_input_width = min(valid_input_width, int(grad_safe_w))

        internal_align_h, internal_align_w = self._compute_internal_alignment()
        align_h = math.lcm(int(self.geometry.output_stride_per_output[0][1]), internal_align_h)
        align_w = math.lcm(int(self.geometry.output_stride_per_output[0][2]), internal_align_w)
        valid_input_height = max(align_h, (valid_input_height // align_h) * align_h)
        valid_input_width = max(align_w, (valid_input_width // align_w) * align_w)
        return valid_input_height, valid_input_width
    def _compute_tile_grid(
        self,
        image_height,
        image_width,
        tile_height,
        tile_width,
        valid_input_height,
        valid_input_width,
    ):
        """Count the grid rows and columns required to cover the image.

        Parameters
        ----------
        image_height, image_width : int
            Full image dimensions in input pixels.
        tile_height, tile_width : int
            Untrimmed tile extent in input pixels.
        valid_input_height, valid_input_width : int
            Step between adjacent tile starts in input pixels.

        Returns
        -------
        tuple of int
            Row count and column count.
        """
        from lightstream.core.geometry import tile_grid
        return tile_grid(image_height, image_width, tile_height, tile_width,
                         valid_input_height, valid_input_width)
    def _iter_input_tiles(
        self,
        image,
        n_rows,
        n_cols,
        valid_input_height,
        valid_input_width,
        tile_height,
        tile_width,
    ):
        """Traverse an aligned grid of input tiles in plan order.

        Parameters
        ----------
        image : torch.Tensor
            Full NCHW image.
        n_rows, n_cols : int
            Tile grid dimensions.
        valid_input_height, valid_input_width : int
            Interior tile step in input pixels.
        tile_height, tile_width : int
            Tile extent in input pixels.

        Yields
        ------
        int, int, Sides
            Input tile origin (y, x) in full input pixels and flags for the
            image boundaries touched by the tile.
        """
        from .image_tile_plan import ImageTilePlan
        yield from ImageTilePlan(
            image_height=int(image.shape[H_DIM]), image_width=int(image.shape[W_DIM]),
            tile_height=tile_height, tile_width=tile_width,
            valid_input_height=valid_input_height, valid_input_width=valid_input_width,
            n_rows=n_rows, n_cols=n_cols, alignment=self._compute_internal_alignment(),
        )
    def _log_and_validate_tile_start(self, input_y, input_x, sides, internal_alignment):
        """Log one tile origin and check its interior sampling phase.

        Parameters
        ----------
        input_y, input_x : int
            Tile origin in full input pixels.
        sides : Sides
            Image boundaries touched by the tile; bottom/right starts may snap.
        internal_alignment : tuple of int
            Height and width lattice multiples.

        Raises
        ------
        AssertionError
            If a start on a non-snapped axis lies off the required lattice.
        """
        align_h, align_w = internal_alignment
        logger.debug(
            "Forward tile start: y=%s, x=%s, sides=%s, internal_alignment=(%s, %s)",
            input_y,
            input_x,
            sides,
            align_h,
            align_w,
        )
        if not sides.bottom:
            assert input_y % align_h == 0, (
                f"Non-bottom-edge tile y-start {input_y} is not a multiple of " f"internal alignment {align_h}"
            )
        if not sides.right:
            assert input_x % align_w == 0, (
                f"Non-right-edge tile x-start {input_x} is not a multiple of " f"internal alignment {align_w}"
            )
    def _tile_start_list(self, tile_iter):
        """Materialize the ordered origins for tile traversal diagnostics.

        Parameters
        ----------
        tile_iter : iterable
            Entries of the form (input_y, input_x, sides).

        Returns
        -------
        list of tuple of int
            Ordered (y, x) starts in full input pixels.
        """
        return [(int(input_y), int(input_x)) for input_y, input_x, _ in tile_iter]
    def _log_forward_tile_starts(self):
        """Log the forward run's recorded input tile origins.

        Notes
        -----
        Reads the active run's tile list and emits a DEBUG message.
        """
        logger.debug("forward tile starts: %s", self._tile_start_list(self._forward_state.tiles))
    def _log_backward_tile_starts(self, tile_iter):
        """Log the input tile origins selected for backward replay.

        Parameters
        ----------
        tile_iter : iterable
            Planned replay entries (input_y, input_x, sides).
        """
        logger.debug("backward tile starts: %s", self._tile_start_list(tile_iter))
    def _validate_backward_tile_iter_matches_forward(self, tile_iter):
        """Check that backward replays the original forward tile starts.

        Parameters
        ----------
        tile_iter : iterable
            Replay entries with origins in input pixels.

        Raises
        ------
        AssertionError
            In debug Python execution, if recorded forward starts exist and
            differ in order or position from the replay starts.
        """
        if not __debug__ or not self._forward_state.tiles:
            return

        forward_starts = self._tile_start_list(self._forward_state.tiles)
        backward_starts = self._tile_start_list(tile_iter)
        assert backward_starts == forward_starts, (
            "Backward tile starts differ from forward tile starts: "
            f"forward={forward_starts}, backward={backward_starts}"
        )

    def _gather_backward_statistics(self, tile):
        # Forward pass with grads enabled
        """Probe gradients to measure output strides and input support.

        Parameters
        ----------
        tile : torch.Tensor
            Constant NCHW tile with requires_grad enabled.

        Notes
        -----
        Runs a grad-enabled probe, seeds unit output gradients over each head's
            valid region, and runs autograd with the measurement hooks installed.
        Updates per-head geometry, output metadata, and the global input
        gradient border loss. Configuration manages gradient mode and cleanup.
        """
        torch.set_grad_enabled(True)
        output = self.stream_module(tile)
        output_tensors, output_spec, output_paths = self._flatten_output_structure(
            output, include_paths=True
        )
        self.geometry.output_spec = output_spec

        # Gather backward statistics
        self.geometry.tile_output_shapes = [out.shape for out in output_tensors]
        self.geometry.tile_output_shape = self.geometry.tile_output_shapes[0]
        self.geometry.output_stride_per_output = []
        self.geometry.output_size_transforms_per_output = []
        gradients = []
        for idx, out in enumerate(output_tensors):
            lost = self.geometry.tile_output_lost_all[idx]
            gradient = torch.zeros(*out.shape, dtype=self.dtype, device=self.device)
            gradient[
                :,
                :,
                lost.top : out.shape[H_DIM] - lost.bottom,
                lost.left : out.shape[W_DIM] - lost.right,
            ] = 1
            gradients.append(gradient)

            p_stats = self._prev_stats(out)
            if p_stats:
                output_stride = p_stats["output_stride"] * torch.tensor(p_stats["stride"])
                output_size_transforms = p_stats.get("output_size_transforms")
            else:
                output_stride = torch.tensor([1, 1, 1])
                output_size_transforms = []

            self.geometry.output_stride_per_output.append(output_stride)
            self.geometry.output_size_transforms_per_output.append(output_size_transforms)

        self.geometry.output_metadata = tuple(
            MappingProxyType(
                {
                    "path": path,
                    "stride": tuple(int(value) for value in stride[-2:]),
                    "shape": tuple(int(value) for value in tensor.shape),
                }
            )
            for path, stride, tensor in zip(
                output_paths, self.geometry.output_stride_per_output, output_tensors
            )
        )

        self.geometry.output_stride = self.geometry.output_stride_per_output[0]
        self.geometry.base_output_stride = self.geometry.output_stride_per_output[0].clone()
        for stride in self.geometry.output_stride_per_output[1:]:
            self.geometry.base_output_stride[1] = min(int(self.geometry.base_output_stride[1]), int(stride[1]))
            self.geometry.base_output_stride[2] = min(int(self.geometry.base_output_stride[2]), int(stride[2]))
        torch.autograd.backward(output_tensors, gradients)

        # tiles can have -1, see backward_statistics_hook
        self.geometry.tile_gradient_lost = self._non_max_border_amount(tile.grad)

        # lost statistics assume you're always in the middle of an image, so left,bottom,top,right lost can always happen
        self._print_verbose("\n", "Input gradient lost", self.geometry.tile_gradient_lost)

    def _gather_forward_statistics(self, tile):
        """Measure the valid output border for each probe head.

        Parameters
        ----------
        tile : torch.Tensor
            Constant NCHW setup tile.

        Notes
        -----
        Runs with grad disabled and records output structure and per-head lost
        borders. The following backward probe uses the recorded borders to seed
        gradients only in each valid output region.
        """
        torch.set_grad_enabled(False)
        output = self.stream_module(tile)
        output_tensors, output_spec, _ = self._flatten_output_structure(output, include_paths=True)
        self.geometry.output_spec = output_spec
        self.geometry.tile_output_lost_all = [self._non_max_border_amount(out) for out in output_tensors]
        self.geometry.tile_output_lost = self.geometry.tile_output_lost_all[0]
        self._print_verbose("\n", "Output lost", self.geometry.tile_output_lost)

    def _resolve_upsample_scale(self, module, inpt, output):
        """Resolve the vertical and horizontal scale of an interpolation layer.

        Parameters
        ----------
        module : torch.nn.Upsample
            Layer supplying an explicit scale when configured.
        inpt : tuple of torch.Tensor
            Layer arguments; the first NCHW tensor supplies the input dimensions.
        output : torch.Tensor
            NCHW output used to infer the scale for size-based interpolation.

        Returns
        -------
        tuple of float
            Height and width scale factors.
        """
        if module.scale_factor is not None:
            sf = module.scale_factor
            if isinstance(sf, tuple):
                return float(sf[-2]), float(sf[-1])
            return float(sf), float(sf)
        in_h, in_w = inpt[0].shape[H_DIM], inpt[0].shape[W_DIM]
        out_h, out_w = output.shape[H_DIM], output.shape[W_DIM]
        return float(out_h) / float(max(1, in_h)), float(out_w) / float(max(1, in_w))

    def _update_output_stride_for_upsample(self, prev_output_stride, scale_h, scale_w):
        """Express the upsample output stride in input-image pixels.

        Parameters
        ----------
        prev_output_stride : torch.Tensor
            (1, height, width) stride before interpolation.
        scale_h, scale_w : float
            Height and width interpolation scale factors.

        Returns
        -------
        torch.Tensor
            Integer stride vector for the upsampled grid.
        """
        out_stride = prev_output_stride.clone().detach().to(torch.float32)
        out_stride[1] = max(1.0, out_stride[1] / max(scale_h, 1e-8))
        out_stride[2] = max(1.0, out_stride[2] / max(scale_w, 1e-8))
        out_stride = torch.round(out_stride).to(torch.long)
        out_stride[0] = 1
        return out_stride

    def _forward_gather_statistics_hook(self, module, inpt, output):
        """Measure border support and trace cumulative geometry for one layer.

        Parameters
        ----------
        module : torch.nn.Module
            Hooked spatial or pointwise module.
        inpt : tuple
            Positional input tensors, with spatial payloads in NCHW order.
        output : torch.Tensor
            Layer output from the active probe.

        Notes
        -----
        The no-grad pass records borders and saves inputs for the backward probe.
        The grad-enabled pass traces upstream records to propagate stride and
        shape transforms, then stores stats by both module and grad function.
        """
        is_upsample = isinstance(module, torch.nn.Upsample)
        is_neighborhood_attention = isinstance(module, NeighborhoodAttention2D)
        is_pointwise_module = _is_spatial_preserving_pointwise_module(module)
        is_merge = isinstance(module, StreamingMerge)
        if is_pointwise_module:
            stride = torch.tensor([1, 1, 1])
            kernel_size = torch.tensor([1, 1, 1])
            padding = torch.tensor([0, 0, 0])
            dilation = torch.tensor([1, 1, 1])
        elif not is_upsample:
            stride, kernel_size, padding, dilation = (
                _triple(module.stride),
                _triple(module.kernel_size),
                _triple(module.padding),
                _triple(getattr(module, "dilation", 1), default=1),
            )
        else:
            stride = torch.tensor([1, 1, 1])
            kernel_size = torch.tensor([1, 1, 1])
            padding = torch.tensor([0, 0, 0])
            dilation = torch.tensor([1, 1, 1])

        if not torch.is_grad_enabled():  # type:ignore
            # Convert strided convolutions/pooling to average pool
            if (not is_upsample and not is_pointwise_module) and (
                isinstance(module, (torch.nn.MaxPool2d))
                or (stride[0] > 1 and stride[0] > kernel_size[0])
                or (stride[1] > 1 and stride[1] > kernel_size[1])
                or (stride[2] > 1 and stride[2] > kernel_size[2])
            ):
                # Pytorch documentation is explicitely against changing output in a forward hook
                # However, since we do not really need the graph or gradients to be correct
                # it shouldn't harm.
                if module.padding != 0:
                    padding = module.padding
                    if not isinstance(module.padding, tuple):
                        padding = [module.padding, module.padding]
                    padded_input = torch.nn.functional.pad(inpt[0], [padding[1], padding[1], padding[0], padding[0]])
                else:
                    padded_input = inpt[0]

                new_output = torch.nn.functional.avg_pool2d(padded_input, kernel_size[1:], stride[1:])
                new_output = torch.sum(new_output, dim=1)[0]
                new_output = new_output > (1 - self.eps) * new_output.max()
                new_output = new_output.expand_as(output[0])

                output[0] = new_output.type(self.dtype)

            # Sum all dimensions (useful for DenseNet-like networks). Channel-only
            # normalization and layer scaling preserve spatial support, but
            # constant setup tensors can make the actual output all zeros, so
            # derive validity from the input.

            # Neighborhood attention has known spatial support, so its output
            # values are neither necessary nor reliable as a validity mask.
            # A merge is different: its result encodes the intersection of its
            # branch masks and must still be inspected.  Other pointwise
            # boundaries inherit validity from their sole input.
            if is_neighborhood_attention:
                input_lost = self._non_max_border_amount(inpt[0])
                support = module.directional_spatial_support
                lost = Lost(
                    input_lost.top + support.top,
                    input_lost.left + support.left,
                    input_lost.bottom + support.bottom,
                    input_lost.right + support.right,
                )
            elif is_merge or not is_pointwise_module:
                lost = self._non_max_border_amount(output)
            else:
                lost = self._non_max_border_amount(inpt[0])
            if (
                is_upsample
                and module.mode == "bilinear"
                and getattr(module, "align_corners", None) in (None, False)
            ):
                scale_h, scale_w = self._resolve_upsample_scale(module, inpt, output)
                # With align_corners=False, the first and last high-resolution
                # samples use PyTorch's edge padding.  That padding is valid at
                # an image boundary but not at an interior tile seam, where the
                # neighbouring low-resolution sample lives in another tile.
                # Keep these samples out of the forward-valid region.  This is
                # independent of the low-resolution dependency mask collected
                # for bilinear backward replay below.
                border_h = math.ceil((scale_h - 1.0) / 2.0)
                border_w = math.ceil((scale_w - 1.0) / 2.0)
                lost = Lost(
                    lost.top + border_h,
                    lost.left + border_w,
                    lost.bottom + border_h,
                    lost.right + border_w,
                )
            # Make output between 0-1 again, so the values do not explode
            output.fill_(0)
            output[
                :,
                :,
                lost.top : output[0, 0].shape[0] - lost.bottom,
                lost.left : output[0, 0].shape[1] - lost.right,
            ] = 1

            module_stats = {
                "lost": lost,
                "output_shape": tuple(output.shape),
                "stride": stride if not is_upsample else torch.tensor([1, 1, 1]),
                "kernel_size": kernel_size,
                "padding": padding,
                "dilation": dilation,
                "module": module,
            }
            if is_neighborhood_attention:
                module_stats["directional_spatial_support"] = module.directional_spatial_support
            if is_upsample:
                module_stats["backward_valid_lost"] = Lost(0, 0, 0, 0)
                module_stats["upsample_forward_output_lost"] = module_stats["lost"]

            self._print_verbose(module, "\n", module_stats["lost"])

            self._saved_tensors[module] = inpt
            self.geometry.module_stats[module] = module_stats
        else:
            module_stats = self.geometry.module_stats[module]

            merge_transforms = None
            merge_resampling = (1, 1)
            if is_merge:
                if inpt[0].shape[-2:] != inpt[1].shape[-2:]:
                    raise ValueError(
                        "StreamingMerge inputs must have compatible spatial shapes; "
                        f"got {tuple(inpt[0].shape[-2:])} and {tuple(inpt[1].shape[-2:])}"
                    )
                input_stats = [self._prev_stats(value) for value in inpt]
                input_transforms = [
                    stats.get("output_size_transforms") if stats is not None else []
                    for stats in input_stats
                ]
                left_grid, right_grid = map(_grid_changing_transforms, input_transforms)
                if left_grid == right_grid:
                    merge_transforms = input_transforms[0]
                input_alignments = [stats.get("resampling_alignment", (1, 1)) if stats else (1, 1)
                                    for stats in input_stats]
                merge_resampling = tuple(math.lcm(*axis) for axis in zip(*input_alignments))
                coordinates = []
                for stats in input_stats:
                    if stats is None:
                        coordinates.append(((1, 1, 1), Lost(0, 0, 0, 0)))
                    else:
                        effective_stride = stats["output_stride"] * torch.as_tensor(stats["stride"])
                        coordinates.append(
                            (
                                tuple(int(value) for value in effective_stride),
                                stats["lost"],
                            )
                        )
                # Aligned paths can have different valid borders, for example
                # a neighborhood-attention branch and its identity shortcut.
                same_stride = coordinates[0][0] == coordinates[1][0]
                same_probe_grid = coordinates[0] == coordinates[1] or merge_transforms is not None
                aligned_resampling = merge_resampling != (1, 1) and all(
                    self.tile_shape[axis] % spacing == 0
                    for axis, spacing in zip((H_DIM, W_DIM), merge_resampling)
                )
                if not same_stride or not (same_probe_grid or aligned_resampling):
                    raise ValueError(
                        "StreamingMerge inputs must have compatible spatial coordinates; "
                        f"got {coordinates[0]} and {coordinates[1]}"
                    )
                if not same_probe_grid:
                    # Matched shape and stride identify the same tensor index
                    # grid when full and tiled inputs share the coarse phase.
                    self.geometry.requires_aligned_input = True

            p_stats = self._prev_stats(output)
            if p_stats:
                prev_output_stride = (
                    p_stats["output_stride"] * p_stats["stride"].clone().detach()
                    if isinstance(p_stats["stride"], torch.Tensor)
                    else p_stats["output_stride"] * torch.tensor(p_stats["stride"])
                )
            else:
                prev_output_stride = torch.tensor([1, 1, 1])

            if is_upsample:
                pre_upsample_output_stride = prev_output_stride.clone().detach()
                scale_h, scale_w = self._resolve_upsample_scale(module, inpt, output)
                output_stride = self._update_output_stride_for_upsample(prev_output_stride, scale_h, scale_w)
                pre_upsample_output_stride = output_stride.clone().detach().to(torch.float32)
                pre_upsample_output_stride[1] *= scale_h
                pre_upsample_output_stride[2] *= scale_w
                pre_upsample_output_stride = torch.round(pre_upsample_output_stride).to(torch.long)
                pre_upsample_output_stride[0] = 1
                module_stats["scale_factor_hw"] = (scale_h, scale_w)
                module_stats["pre_upsample_output_stride"] = pre_upsample_output_stride
            else:
                output_stride = prev_output_stride

            resampling = p_stats.get("resampling_alignment", (1, 1)) if p_stats else (1, 1)
            if is_merge:
                resampling = merge_resampling
            elif (is_upsample and module.size is None and module.mode == "bilinear" and not module.align_corners
                  and all(scale >= 1 and scale == int(scale) for scale in (scale_h, scale_w))):
                resampling = tuple(math.lcm(previous, int(spacing))
                                   for previous, spacing in zip(resampling, pre_upsample_output_stride[-2:]))
            if resampling != (1, 1):
                module_stats["resampling_alignment"] = resampling

            previous_transforms = p_stats.get("output_size_transforms") if p_stats else []
            if is_merge:
                module_stats["output_size_transforms"] = merge_transforms
            elif previous_transforms is None or is_upsample:
                # The legacy delta calculation remains the safe fallback for
                # paths containing transforms that cannot be represented by a
                # convolution size formula.
                module_stats["output_size_transforms"] = None
            elif isinstance(module, torch.nn.Conv2d):
                module_stats["output_size_transforms"] = [
                    *previous_transforms,
                    {
                        "kernel_size": tuple(int(v) for v in module.kernel_size),
                        "dilation": tuple(int(v) for v in module.dilation),
                        "padding": tuple(int(v) for v in module.padding),
                        "stride": tuple(int(v) for v in module.stride),
                    },
                ]
            elif is_pointwise_module or is_neighborhood_attention:
                module_stats["output_size_transforms"] = list(previous_transforms)
            else:
                module_stats["output_size_transforms"] = None

            output_stride = output_stride.clone().detach()
            output_stride[0] = 1
            module_stats["output_stride"] = output_stride
            if is_upsample:
                module_stats["post_upsample_output_stride"] = output_stride
            self._stats_per_grad_fn[output.grad_fn] = module_stats
            self.geometry.module_stats[module] = module_stats

    def _bilinear_upsample_backward_input_valid_mask(self, grad_output, grad_input, grad_lost, scale_h, scale_w):
        """Identify low-resolution gradient cells with wholly valid output support.

        Parameters
        ----------
        grad_output, grad_input : torch.Tensor
            High- and low-resolution NCHW gradients of the upsample operation.
        grad_lost : Lost
            Invalid border widths in high-resolution output pixels.
        scale_h, scale_w : float
            Interpolation scale in height and width.

        Returns
        -------
        torch.Tensor
            Boolean (input_height, input_width) mask on the gradient device.
            True cells have at least one contributor and no contributors beyond
            the valid output box under the half-pixel interpolation rule.
        """
        out_h, out_w = int(grad_output.shape[H_DIM]), int(grad_output.shape[W_DIM])
        in_h, in_w = int(grad_input.shape[H_DIM]), int(grad_input.shape[W_DIM])
        device = grad_output.device

        high_valid_y0 = int(grad_lost.top)
        high_valid_y1 = out_h - int(grad_lost.bottom)
        high_valid_x0 = int(grad_lost.left)
        high_valid_x1 = out_w - int(grad_lost.right)

        def contributing_outputs(input_idx, out_size, scale):
            """Find output positions that interpolate from one input position.

            Parameters
            ----------
            input_idx : int
                Low-resolution index on one axis.
            out_size : int
                High-resolution length on the same axis.
            scale : float
                Interpolation scale for that axis.

            Returns
            -------
            list of int
                High-resolution indices whose half-pixel floor or ceiling matches
                the input index.
            """
            outputs = []
            for out_idx in range(out_size):
                src = (float(out_idx) + 0.5) / float(scale) - 0.5
                lo = math.floor(src)
                hi = math.ceil(src)
                if input_idx == lo or input_idx == hi:
                    outputs.append(out_idx)
            return outputs

        y_valid = []
        for in_y in range(in_h):
            outputs = contributing_outputs(in_y, out_h, scale_h)
            y_valid.append(bool(outputs) and all(high_valid_y0 <= out_y < high_valid_y1 for out_y in outputs))

        x_valid = []
        for in_x in range(in_w):
            outputs = contributing_outputs(in_x, out_w, scale_w)
            x_valid.append(bool(outputs) and all(high_valid_x0 <= out_x < high_valid_x1 for out_x in outputs))

        valid_mask = torch.zeros((in_h, in_w), dtype=torch.bool, device=device)
        for in_y, valid_y in enumerate(y_valid):
            if not valid_y:
                continue
            for in_x, valid_x in enumerate(x_valid):
                if valid_x:
                    valid_mask[in_y, in_x] = True
        return valid_mask

    def _backward_gather_statistics_hook(self, module, grad_in, grad_out):
        """Measure local gradient support and propagate the backward probe.

        Parameters
        ----------
        module : torch.nn.Module
            Layer currently receiving the backward hook.
        grad_in, grad_out : tuple
            Input and output gradient arguments. The first spatial element is
            the NCHW probe tensor when present.

        Returns
        -------
        tuple or None
            Replacement input gradients for continued geometry measurement, or
            None when no input gradient is available.

        Notes
        -----
        Records output-gradient lost borders and input-gradient valid borders.
        Bilinear interpolation additionally records low-resolution losses from
        the complete-support mask.
        """
        is_upsample = isinstance(module, torch.nn.Upsample)
        is_neighborhood_attention = isinstance(module, NeighborhoodAttention2D)
        is_pointwise_module = _is_spatial_preserving_pointwise_module(module)
        if is_pointwise_module:
            stride = torch.tensor([1, 1, 1])
            kernel_size = torch.tensor([1, 1, 1])
            _padding = torch.tensor([0, 0, 0])
            dilation = torch.tensor([1, 1, 1])
        elif not is_upsample:
            stride, kernel_size, _padding, dilation = (
                _triple(module.stride),
                _triple(module.kernel_size),
                _triple(module.padding),
                _triple(getattr(module, "dilation", 1), default=1),
            )
        else:
            stride = torch.tensor([1, 1, 1])
            kernel_size = torch.tensor([1, 1, 1])
            _padding = torch.tensor([0, 0, 0])
            dilation = torch.tensor([1, 1, 1])
        dilation_h, dilation_w = dilation[1], dilation[2]
        kernel_h, kernel_w = kernel_size[1], kernel_size[2]
        effective_kernel_h = dilation_h * (kernel_h - 1) + 1
        effective_kernel_w = dilation_w * (kernel_w - 1) + 1
        if grad_in[0] is not None:
            # We sum over the channels to deal with networks that do different operations
            # on groups of channels. Channel-only normalization and layer scaling are pointwise in space,
            # so derive validity from grad_out instead of value-dependent grad_in.
            f_grad = torch.sum(grad_out[0] if is_pointwise_module else grad_in[0], dim=1)[0]
            if isinstance(module, (torch.nn.MaxPool2d)):
                # MaxPool shifts indices around, which break the calculation to
                # find valid gradient values. To fix this we do an average pool
                # with the same kernel-size and stride and repeat using the stride.

                # We have the input gradient for a max pool right now
                # The following computes the input gradient for an average pool instead
                # compute the output of the average pool, and multiply by output gradient

                # from forward statistics hook, modified input
                inpt = self._saved_tensors[module]
                padded_inpt = inpt[0]

                if module.padding != 0:
                    padded_inpt = torch.nn.functional.pad(
                        inpt[0],
                        [
                            module.padding,
                            module.padding,
                            module.padding,
                            module.padding,
                        ],
                        value=-1,
                    )

                new_outpt = torch.nn.functional.avg_pool2d(padded_inpt, kernel_size[1:], stride[1:])[0]
                new_outpt = torch.sum(new_outpt, dim=0)

                f_grad = torch.sum(grad_out[0], dim=1)[0]
                f_grad = f_grad * new_outpt
                f_grad = f_grad.cpu()
                f_grad = np.repeat(f_grad, stride[1], axis=0)
                f_grad = np.repeat(f_grad, stride[2], axis=1)
                grad = np.zeros(grad_in[0].shape[2:])

                self._print_verbose("testing shape gradient fix")
                grad[: f_grad.shape[0], : f_grad.shape[1]] = f_grad[: grad.shape[0], : grad.shape[1]]

                f_grad = torch.from_numpy(grad)
                f_grad = f_grad.to(self.device)

            if grad_out[0].numel() == 0 or torch.count_nonzero(grad_out[0]) == 0:
                # Some connected branches (e.g. zero-scaled passthrough links for graph connectivity)
                # produce valid but all-zero gradients during stats gathering; skip border inference.
                return grad_in

            grad_lost = self._non_max_border_amount(grad_out[0])

            self._print_verbose(module, "\n", grad_lost)
            self.geometry.module_stats[module]["grad_lost"] = grad_lost

            if is_upsample and module.mode == "bilinear" and getattr(module, "align_corners", None) in (None, False):
                scale_h, scale_w = self._resolve_upsample_scale(module, grad_in, grad_out[0])
                input_valid_mask = self._bilinear_upsample_backward_input_valid_mask(
                    grad_out[0], grad_in[0], grad_lost, scale_h, scale_w
                )
                input_lost_probe = input_valid_mask[None, None].expand(
                    grad_in[0].shape[B_DIM],
                    grad_in[0].shape[C_DIM],
                    *input_valid_mask.shape,
                )
                self.geometry.module_stats[module]["upsample_backward_input_lost"] = self._non_max_border_amount(
                    input_lost_probe.to(dtype=self.dtype) * 10 - 1
                )

            valid_grad = f_grad > (1 - self.eps) * f_grad.max()

            if is_neighborhood_attention:
                # A retained query contributes through every key/value in its
                # halo.  Overlapping replay tiles therefore carry additive,
                # partial input gradients rather than duplicate gradients to
                # discard.  Keep the complete tile input active and let tensor
                # view accumulation assemble those contributions globally.
                valid_grad.fill_(True)

            # When the effective kernel is larger than the stride we have some
            # _overlap_ of gradients, this overlap makes extra positions in the
            # input gradient invalid. Dilation increases the effective receptive
            # field, so use the effective kernel rather than the raw kernel size.
            # Pointwise spatial-preserving channel modules have no additional spatial loss.
            if (not is_upsample and not is_pointwise_module) and (
                (stride[1] > 1 and effective_kernel_h > stride[1])
                or (stride[2] > 1 and effective_kernel_w > stride[2])
            ):
                valid_lost = self._non_max_border_amount(f_grad)
                valid_grad.fill_(0)
                overlap_rows = effective_kernel_h - stride[1]
                overlap_cols = effective_kernel_w - stride[2]
                valid_grad[
                    valid_lost.top + overlap_rows : valid_grad.shape[0] - valid_lost.bottom - overlap_rows,
                    valid_lost.left + overlap_cols : valid_grad.shape[1] - valid_lost.right - overlap_cols,
                ] = 1

            # Statistics tiles may contain more than one sample.  Every sample
            # has the same synthetic spatial validity mask, but a backward hook
            # must preserve the complete NCHW shape of its input gradient.
            new_grad_in = valid_grad[None, None].expand(
                grad_in[0].shape[B_DIM],
                grad_in[0].shape[C_DIM],
                *valid_grad.shape,
            )
            new_grad_in = new_grad_in.type(self.dtype) * 10 - 1
            new_grad_in_lost = self._non_max_border_amount(new_grad_in)
            self.geometry.module_stats[module]["backward_valid_lost"] = new_grad_in_lost
            self.geometry.module_stats[module]["side_aware_grad_lost"] = {
                "interior": grad_lost,
                "top": Lost(0, grad_lost.left, grad_lost.bottom, grad_lost.right),
                "bottom": Lost(grad_lost.top, grad_lost.left, 0, grad_lost.right),
                "left": Lost(grad_lost.top, 0, grad_lost.bottom, grad_lost.right),
                "right": Lost(grad_lost.top, grad_lost.left, grad_lost.bottom, 0),
            }

            return (new_grad_in, *grad_in[1:])

    def _prev_stats(self, grad_fn):
        """Find the first measured ancestor in a probe autograd graph.

        Parameters
        ----------
        grad_fn : torch.Tensor or autograd node
            Starting tensor or node from which to walk next_functions.

        Returns
        -------
        dict or None
            First statistics entry found in depth-first edge order, if any.
        """
        if hasattr(grad_fn, "grad_fn"):
            grad_fn = grad_fn.grad_fn

        prev_stats = None

        if grad_fn in self._stats_per_grad_fn:
            prev_stats = self._stats_per_grad_fn[grad_fn]
            return prev_stats
        elif hasattr(grad_fn, "next_functions") and len(grad_fn.next_functions) > 0:
            children = [x[0] for x in grad_fn.next_functions]

            for x in children:
                prev_stats = self._prev_stats(x)
                if prev_stats is not None:
                    break
            return prev_stats
        return prev_stats

