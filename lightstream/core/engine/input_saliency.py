"""Register the input gradient hook and assemble CPU saliency maps from tile contributions.

Images and gradients use NCHW layout. Saliency maps accumulate input-pixel contributions on CPU.
"""

from ._shared import (logger, Box, H_DIM, List, Lost, StreamingConv2d, W_DIM, _new_value_indices, _triple, torch)

class InputSaliencyMixin:
    """Register and handle input-gradient assembly for streaming.
    """
    def _register_input_saliency_hook(self):
        """Register one backward hook on the first three-channel streaming convolution when saliency is enabled.
        """
        self.saliency_input_module = None
        if self.gather_input_gradient:

            def back_lambda(module, grad_in, grad_out):
                """Pass the PyTorch backward hook arguments to the engine callback.

                Notes
                -----
                Images and gradients use NCHW layout. Saliency maps accumulate input-pixel contributions on CPU.

                Parameters
                ----------
                module : StreamingConv2d
                    Module whose streaming or geometry state is inspected or changed.
                grad_in : tuple of torch.Tensor
                    Tuple of input gradients supplied by PyTorch.
                grad_out : tuple of torch.Tensor
                    Tuple of output gradients supplied by PyTorch.
                """
                return self._backward_saliency_hook(module, grad_in, grad_out)

            for mod in self.stream_module.modules():
                if isinstance(mod, StreamingConv2d):
                    if mod.in_channels == 3:
                        self.saliency_input_module = mod
                        back_handle = mod.register_full_backward_hook(back_lambda)
                        self._hooks.append(back_handle)
                        # Saliency describes the model input, not later RGB-like feature maps.
                        break
    def _backward_saliency_hook(
        self,
        module: StreamingConv2d,
        grad_in,
        grad_out,
        is_bias=False,
        change_grad=True,
    ):
        """Accumulate each input-tile gradient at its image-space location and record optional diagnostics.

        Parameters
        ----------
        module : StreamingConv2d
            Module whose streaming or geometry state is inspected or changed.
        grad_in : tuple of torch.Tensor
            Tuple of input gradients supplied by PyTorch.
        grad_out : tuple of torch.Tensor
            Tuple of output gradients supplied by PyTorch.
        is_bias : bool
            Legacy hook argument; currently unused.
        change_grad : bool
            Legacy hook argument; currently unused.
        """
        stride: List[int] = _triple(module.stride)  # type:ignore
        raw_input_grad = grad_in[0]

        # Trim gradient of invalid values
        sides = module.input_loc.sides
        grad_lost = module.grad_lost  # type: Lost

        lost_top = grad_lost.top if not sides.top else 0
        lost_bottom = grad_lost.bottom if not sides.bottom else 0
        lost_left = grad_lost.left if not sides.left else 0
        lost_right = grad_lost.right if not sides.right else 0
        lost = Lost(lost_top, lost_left, lost_bottom, lost_right)

        grad = grad_out[0]
        valid_grad = grad[
            :,
            :,
            lost_top : grad.shape[H_DIM] - lost_bottom,
            lost_left : grad.shape[W_DIM] - lost_right,
        ]

        output_stride = module.output_stride * torch.tensor(stride)
        input_loc = module.input_loc

        # Move the location according to how many pixels have been trimmed
        # this will be the location of the valid gradient of this layer in relation
        # to the actual gradient in a normal backpass
        data_loc_y = int(input_loc.y // output_stride[1]) + lost_top
        data_loc_x = int(input_loc.x // output_stride[2]) + lost_left

        data_loc = Box(data_loc_y, 0, data_loc_x, 0, input_loc.sides)

        # Calculate which part of the gradient is 'new'
        old_value_indices = self.saliency_old_indices
        new_output_box, updated_total_indices = _new_value_indices(valid_grad.shape, data_loc, old_value_indices)

        if module.in_channels == 3:
            valid_grad_in = raw_input_grad[
                :,
                :,
                lost.top * stride[1] : grad_in[0].shape[2] - lost.bottom * stride[1],
                lost.left * stride[2] : grad_in[0].shape[3] - lost.right * stride[2],
            ]

            relevant_input_grad = valid_grad_in[
                :,
                :,
                new_output_box.y * stride[1] : new_output_box.y * stride[1] + new_output_box.height * stride[1],
                new_output_box.x * stride[2] : new_output_box.x * stride[2] + new_output_box.width * stride[2],
            ]

            destination = (
                slice(None),
                slice(None),
                slice(
                    updated_total_indices.y * stride[1],
                    updated_total_indices.height * stride[1],
                ),
                slice(
                    updated_total_indices.x * stride[2] - relevant_input_grad.shape[3],
                    updated_total_indices.x * stride[2],
                ),
            )

            diagnose_saliency_assembly = getattr(
                self, "diagnose_saliency_assembly", False
            )
            if diagnose_saliency_assembly:
                destination_bounds = (
                    destination[2].start,
                    destination[2].stop,
                    destination[3].start,
                    destination[3].stop,
                )
                destination_2d = self._saliency_diagnostic_destination_coverage[
                    destination[2], destination[3]
                ]
                overlaps_previous = bool(destination_2d.any().item())
                destination_2d.fill_(True)
                self.saliency_diagnostic_records.append(
                    {
                        "input_loc": {"y": int(input_loc.y), "x": int(input_loc.x)},
                        "sides": {
                            "top": bool(sides.top), "left": bool(sides.left),
                            "bottom": bool(sides.bottom), "right": bool(sides.right),
                        },
                        "stride": tuple(int(value) for value in stride),
                        "output_stride": tuple(int(value) for value in module.output_stride),
                        "grad_lost": {
                            "top": int(grad_lost.top), "left": int(grad_lost.left),
                            "bottom": int(grad_lost.bottom), "right": int(grad_lost.right),
                        },
                        "raw_shape": tuple(raw_input_grad.shape),
                        "post_grad_lost_shape": tuple(valid_grad_in.shape),
                        "post_ownership_shape": tuple(relevant_input_grad.shape),
                        "raw_nonzero": int(raw_input_grad.count_nonzero().item()),
                        "post_grad_lost_nonzero": int(valid_grad_in.count_nonzero().item()),
                        "post_ownership_nonzero": int(relevant_input_grad.count_nonzero().item()),
                        "new_output_box": {
                            "y": int(new_output_box.y), "height": int(new_output_box.height),
                            "x": int(new_output_box.x), "width": int(new_output_box.width),
                        },
                        "updated_total_indices": {
                            "y": int(updated_total_indices.y),
                            "height": int(updated_total_indices.height),
                            "x": int(updated_total_indices.x),
                            "width": int(updated_total_indices.width),
                        },
                        "destination_slices": destination_bounds,
                        "candidate_destination_slices": {
                            "raw": (
                                int(input_loc.y), int(input_loc.x),
                                int(input_loc.y) + raw_input_grad.shape[2],
                                int(input_loc.x) + raw_input_grad.shape[3],
                            ),
                            "grad_lost": (
                                int(input_loc.y) + lost.top * stride[1],
                                int(input_loc.x) + lost.left * stride[2],
                                int(input_loc.y) + lost.top * stride[1] + valid_grad_in.shape[2],
                                int(input_loc.x) + lost.left * stride[2] + valid_grad_in.shape[3],
                            ),
                            "ownership": (
                                destination[2].start, destination[3].start,
                                destination[2].stop, destination[3].stop,
                            ),
                        },
                        "destination_overlaps_previous": overlaps_previous,
                    }
                )
                raw_cpu = raw_input_grad.detach().cpu()
                valid_cpu = valid_grad_in.detach().cpu()
                relevant_cpu = relevant_input_grad.detach().cpu()
                raw_destination = (
                    slice(None), slice(None),
                    slice(int(input_loc.y), int(input_loc.y) + raw_cpu.shape[2]),
                    slice(int(input_loc.x), int(input_loc.x) + raw_cpu.shape[3]),
                )
                valid_y = int(input_loc.y) + lost.top * stride[1]
                valid_x = int(input_loc.x) + lost.left * stride[2]
                valid_destination = (
                    slice(None), slice(None), slice(valid_y, valid_y + valid_cpu.shape[2]),
                    slice(valid_x, valid_x + valid_cpu.shape[3]),
                )
                for name, target, source, additive in (
                    ("raw", raw_destination, raw_cpu, True),
                    ("grad_lost", valid_destination, valid_cpu, True),
                    ("ownership", destination, relevant_cpu, True),
                    ("production", raw_destination, raw_cpu, True),
                ):
                    candidate = self.saliency_diagnostic_maps.get(name)
                    if candidate is not None:
                        if additive:
                            candidate[target] += source
                        else:
                            candidate[target] = source
                    if name != "production":
                        count_maps = getattr(
                            self, "saliency_diagnostic_write_count_maps", None
                        )
                        if count_maps is None:
                            # Support diagnostic hooks invoked directly by tests
                            # and downstream tooling, without a forward setup.
                            count_maps = {
                                key: torch.zeros_like(value, dtype=torch.int32)
                                if value is not None else None
                                for key, value in self.saliency_diagnostic_maps.items()
                                if key != "production"
                            }
                            self.saliency_diagnostic_write_count_maps = count_maps
                            self.saliency_diagnostic_count_maps = count_maps
                        count_map = count_maps.get(name)
                        if count_map is not None:
                            # Count each contribution before accumulation.  The
                            # accumulated value cannot reveal writes that cancel.
                            count_map[target] += source.ne(0).to(count_map.dtype)

            # Input-tile gradients are dependency contributions, not mutually
            # exclusive output ownership regions.  Accumulate the complete
            # gradient at the input tile's true image location.  In particular,
            # ``input_loc`` is already in input pixels and must not be scaled by
            # the first convolution's stride.
            raw_input_grad = raw_input_grad.detach().cpu()
            raw_destination = (
                slice(None),
                slice(None),
                slice(int(input_loc.y), int(input_loc.y) + raw_input_grad.shape[2]),
                slice(int(input_loc.x), int(input_loc.x) + raw_input_grad.shape[3]),
            )
            self.saliency_map[raw_destination] += raw_input_grad
            if diagnose_saliency_assembly or hasattr(self, "saliency_coverage_map"):
                self.saliency_coverage_map[raw_destination] = True
                self.saliency_nonzero_coverage_map[raw_destination] |= raw_input_grad.ne(0)

            del relevant_input_grad
            del valid_grad_in
        return grad_in


def initialize_input_saliency(engine, image):
    """Allocate the requested input-gradient and diagnostic maps."""
    engine.saliency_map = torch.zeros(image.shape, dtype=engine.dtype, device="cpu")
    if getattr(engine, "diagnose_saliency_assembly", False):
        engine.saliency_coverage_map = torch.zeros(image.shape, dtype=torch.bool, device="cpu")
        engine.saliency_nonzero_coverage_map = torch.zeros(
            image.shape, dtype=torch.bool, device="cpu"
        )
        engine.saliency_diagnostic_records = []
        engine._saliency_diagnostic_destination_coverage = torch.zeros(
            image.shape[-2:], dtype=torch.bool, device="cpu"
        )
        engine.saliency_diagnostic_maps = {}
        engine.saliency_diagnostic_write_count_maps = {}
        candidate_names = ["raw", "grad_lost", "ownership", "production"]
        for name in candidate_names:
            try:
                engine.saliency_diagnostic_maps[name] = torch.zeros(
                    image.shape, dtype=engine.dtype, device="cpu"
                )
            except (RuntimeError, MemoryError):
                logger.warning(
                    "Unable to allocate saliency diagnostic candidate map %r; "
                    "continuing with metadata only.",
                    name,
                )
                engine.saliency_diagnostic_maps[name] = None
        count_names = ("raw", "grad_lost", "ownership")
        for name in count_names:
            try:
                engine.saliency_diagnostic_write_count_maps[name] = torch.zeros(
                    image.shape, dtype=torch.int32, device="cpu"
                )
            except (RuntimeError, MemoryError):
                logger.warning(
                    "Unable to allocate saliency diagnostic write-count map %r; "
                    "continuing without write-count diagnostics.",
                    name,
                )
                engine.saliency_diagnostic_write_count_maps[name] = None
        # Keep the shorter name as an alias for callers that treat these
        # alongside ``saliency_diagnostic_maps``.
        engine.saliency_diagnostic_count_maps = (
            engine.saliency_diagnostic_write_count_maps
        )

