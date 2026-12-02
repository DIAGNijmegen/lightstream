from ._shared import (ChannelLayerNorm, LayerScale, Lost, NeighborhoodAttention2D, StreamingChannelLayerNorm, StreamingConv2d, StreamingLayerScale, StreamingMerge, StreamingNeighborhoodAttention2D, StreamingUpsample2d, _is_spatial_preserving_pointwise_module, copy, torch)
from lightstream.core.reducers import AdditiveReducer
from lightstream.core.reducers.adapter import ReducerAdapter

class ModelConfigurationMixin:
    def _print_verbose(self, *args: object, **kwargs: object) -> None:
        if self.verbose:
            print(*args, **kwargs)
    def _configure(self):
        # Save current model and cudnn flags, since we need to change them and restore later
        state_dict = self._save_parameters()
        original_modules = [(module, dict(module._modules), module.training)
                            for module in self.stream_module.modules()]
        original_gradients = [(parameter, None if parameter.grad is None else parameter.grad.detach().clone())
                              for parameter in self.stream_module.parameters()]
        (
            old_deterministic_flag,
            old_benchmark_flag,
        ) = self._set_cudnn_flags_to_determistic()
        previous_grad_enabled = torch.is_grad_enabled()
        try:
            self._reset_parameters_to_constant()

            # Add hooks to each layer to gather statistics
            self._add_hooks_for_statistics()
            self._set_reducer_passthrough(True)
            self._set_channel_layer_norm_statistics_passthrough(True)

            # We need to temporary store statistics per layer to keep track of the
            # total output stride at each layer
            self._stats_per_grad_fn = {}

            # TODO; temp hack for tile sizes too big on gpu,
            # we need float32 precision
            original_device = self.device
            if self.statistics_on_cpu:
                self.stream_module = self.stream_module.cpu()
                self.device = torch.device("cpu")  # type:ignore

            # Create all-ones tile
            tile = torch.ones(self.tile_shape, dtype=self.dtype, requires_grad=True, device=self.device)

            self._set_streaming_merge_statistics_mode(True)
            try:
                self._gather_forward_statistics(tile)
                self._print_verbose("")
                self._gather_backward_statistics(tile)
            finally:
                self._set_streaming_merge_statistics_mode(False)

            # TODO; temp hack for tile sizes too big on gpu,
            if self.statistics_on_cpu:
                self.stream_module = self.stream_module.to(original_device)
                self.device = original_device

            # Remove all hooks and add hooks for correcting gradients
            # during lightstream
            self._remove_hooks()
            self._set_reducer_passthrough(False)
            self._set_channel_layer_norm_statistics_passthrough(False)
            #
            self._restore_parameters(state_dict)
            for module, _, training in original_modules:
                module.training = training
            self._capture_public_output_spec()
            self._streaming_reducers = []
            self.stream_module = self._convert_modules_for_streaming(self.stream_module)
            self.geometry.required_input_alignment = self._compute_internal_alignment()
            self._add_hooks_for_streaming()

            # Remove temporary data
            self._saved_tensors = {}
            del self._stats_per_grad_fn

            # Zero the gradients
            for param in self.stream_module.parameters():
                if param.grad is not None:
                    param.grad.data.zero_()

            self._set_cudnn_flags(old_deterministic_flag, old_benchmark_flag)
            del state_dict
        except BaseException:
            self._set_streaming_merge_statistics_mode(False)
            self._remove_hooks()
            # Conversion mutates child references in place. Restore the exact
            # original tree before restoring parameter values and mode flags.
            for module, children, training in original_modules:
                module._modules.clear()
                module._modules.update(children)
                module.training = training
            self._set_reducer_passthrough(False)
            self._set_channel_layer_norm_statistics_passthrough(False)
            if self.statistics_on_cpu:
                self.stream_module = self.stream_module.to(self.device if 'original_device' not in locals() else original_device)
                if 'original_device' in locals():
                    self.device = original_device
            self._restore_parameters(state_dict)
            for parameter, gradient in original_gradients:
                parameter.grad = gradient
            self._set_cudnn_flags(old_deterministic_flag, old_benchmark_flag)
            raise
        finally:
            torch.set_grad_enabled(previous_grad_enabled)

    def _capture_public_output_spec(self) -> None:
        """Capture user-facing output structure with reducers in normal (non-passthrough) mode."""
        spec_tile = torch.ones(self.tile_shape, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            output = self.stream_module(spec_tile)
        _, output_spec = self._flatten_output_structure(output)
        self.geometry.output_spec = output_spec
    def _set_reducer_passthrough(self, enabled: bool):
        for mod in self.stream_module.modules():
            if isinstance(mod, AdditiveReducer):
                mod._streaming_passthrough = enabled
    def _set_streaming_merge_statistics_mode(self, enabled: bool):
        for mod in self.stream_module.modules():
            if isinstance(mod, StreamingMerge):
                mod._streaming_statistics_mode = enabled
    def _set_channel_layer_norm_statistics_passthrough(self, enabled: bool):
        for mod in self.stream_module.modules():
            if isinstance(mod, ChannelLayerNorm):
                mod._streaming_statistics_passthrough = enabled
    def _convert_modules_for_streaming(self, module):
        # Ordering is significant for subclasses and wrapper modules.
        conversion_table = (
            (torch.nn.Conv2d, self._convert_conv, False),
            (NeighborhoodAttention2D, self._convert_neighborhood_attention, True),
            (torch.nn.Upsample, self._convert_upsample, False),
            (LayerScale, self._convert_layer_scale, True),
            (ChannelLayerNorm, self._convert_layer_norm, True),
            (AdditiveReducer, self._convert_additive_reducer, True),
        )
        mod, leaf = module, False
        for source_type, convert, leaf in conversion_table:
            if isinstance(module, source_type):
                if source_type is NeighborhoodAttention2D and isinstance(module, StreamingNeighborhoodAttention2D):
                    mod, leaf = module, True
                else:
                    mod = convert(module)
                break
        else:
            leaf = False
        if not leaf:
            for name, child in module.named_children():
                mod.add_module(name, self._convert_modules_for_streaming(child))
        return mod

    def _convert_conv(self, module):
        mod = module
        if module in self.geometry.module_stats:
            mod = StreamingConv2d.from_torch_conv2d(module)
            mod.grad_lost = self.geometry.module_stats[module]["grad_lost"]
            mod.output_stride = self.geometry.module_stats[module]["output_stride"]
            self.geometry.module_stats[mod] = self.geometry.module_stats[module]
            del self.geometry.module_stats[module]
        return mod

    def _convert_neighborhood_attention(self, module):
        mod = module
        mod = StreamingNeighborhoodAttention2D.from_reference(module)
        if module in self.geometry.module_stats:
            stats = self.geometry.module_stats[module]
            mod.grad_lost = stats.get("grad_lost", module.directional_spatial_support)
            mod.output_stride = stats.get("output_stride", torch.tensor([1, 1, 1]))
            self.geometry.module_stats[mod] = stats
            del self.geometry.module_stats[module]
        return mod

    def _convert_upsample(self, module):
        mod = module
        mod = StreamingUpsample2d.from_torch_upsample(module)
        if module in self.geometry.module_stats:
            stats = self.geometry.module_stats[module]
            mod.grad_lost = stats.get("grad_lost", Lost(0, 0, 0, 0))
            mod.output_stride = stats.get(
                "post_upsample_output_stride",
                stats.get("output_stride", torch.tensor([1, 1, 1])),
            )
            mod.pre_upsample_output_stride = stats.get("pre_upsample_output_stride")
            if mod.pre_upsample_output_stride is None:
                scale_h, scale_w = stats.get("scale_factor_hw", (mod.scale_factor, mod.scale_factor))
                if isinstance(scale_h, tuple):
                    scale_h, scale_w = scale_h[-2], scale_h[-1]
                if scale_h is None or scale_w is None:
                    scale_h, scale_w = 1.0, 1.0
                mod.pre_upsample_output_stride = mod.output_stride.clone().detach().to(torch.float32)
                mod.pre_upsample_output_stride[1] *= float(scale_h)
                mod.pre_upsample_output_stride[2] *= float(scale_w)
                mod.pre_upsample_output_stride = torch.round(mod.pre_upsample_output_stride).to(torch.long)
                mod.pre_upsample_output_stride[0] = 1
                stats["pre_upsample_output_stride"] = mod.pre_upsample_output_stride
            stats.setdefault("post_upsample_output_stride", mod.output_stride)
            for key in (
                "scale_factor_hw",
                "pre_upsample_output_stride",
                "post_upsample_output_stride",
                "grad_lost",
                "side_aware_grad_lost",
                "backward_valid_lost",
                "upsample_forward_output_lost",
            ):
                if key in stats and hasattr(mod, key):
                    setattr(mod, key, stats[key])
            if mod.mode == "bilinear" and "upsample_backward_input_lost" in stats:
                mod.upsample_backward_input_lost = stats["upsample_backward_input_lost"]
            else:
                mod.upsample_backward_input_lost = None
            self.geometry.module_stats[mod] = self.geometry.module_stats[module]
            del self.geometry.module_stats[module]
        return mod

    def _convert_layer_scale(self, module):
        mod = module
        mod = StreamingLayerScale.from_layer_scale(module)
        if module in self.geometry.module_stats:
            stats = self.geometry.module_stats[module]
            if "grad_lost" in stats:
                mod.grad_lost = stats["grad_lost"]
            if "output_stride" in stats:
                mod.output_stride = stats["output_stride"]
            self.geometry.module_stats[mod] = stats
            del self.geometry.module_stats[module]
        return mod

    def _convert_layer_norm(self, module):
        mod = module
        mod = StreamingChannelLayerNorm.from_channel_layer_norm(module)
        if module in self.geometry.module_stats:
            stats = self.geometry.module_stats[module]
            if "grad_lost" in stats:
                mod.grad_lost = stats["grad_lost"]
            if "output_stride" in stats:
                mod.output_stride = stats["output_stride"]
            self.geometry.module_stats[mod] = stats
            del self.geometry.module_stats[module]
        # ChannelLayerNorm and StreamingChannelLayerNorm both wrap a
        # torch.nn.LayerNorm child internally. Treat the wrapper as a leaf
        # while parent modules continue recursing so conversion preserves
        # compatible state-dict keys like ``norm.weight`` and ``norm.bias``.
        return mod

    def _convert_additive_reducer(self, module):
        mod = module
        mod = ReducerAdapter(module)
        self._streaming_reducers.append(mod)
        return mod

    def _reset_converted_modules(self, module):
        mod = module
        if isinstance(module, StreamingConv2d):
            mod = module.to_torch_conv2d()
            if module not in self.geometry.module_stats:
                stats = {}
                stats["grad_lost"] = module.grad_lost
                stats["output_stride"] = module.output_stride
                self.geometry.module_stats[mod] = stats
            else:
                self.geometry.module_stats[mod] = self.geometry.module_stats[module]
                del self.geometry.module_stats[module]
        elif isinstance(module, StreamingNeighborhoodAttention2D):
            mod = module.to_reference()
            stats = self.geometry.module_stats.pop(module, None)
            if stats is None:
                stats = {
                    "grad_lost": module.grad_lost,
                    "output_stride": module.output_stride,
                    "stride": torch.tensor([1, 1, 1]),
                    "directional_spatial_support": module.directional_spatial_support,
                }
            self.geometry.module_stats[mod] = stats
            return mod
        elif isinstance(module, StreamingUpsample2d):
            mod = module.to_torch_upsample()
            if module not in self.geometry.module_stats:
                stats = {}
                stats["grad_lost"] = module.grad_lost
                stats["pre_upsample_output_stride"] = module.pre_upsample_output_stride
                stats["output_stride"] = module.output_stride
                stats["post_upsample_output_stride"] = module.output_stride
                stats["backward_valid_lost"] = module.backward_valid_lost
                stats["upsample_backward_input_lost"] = module.upsample_backward_input_lost
                stats["upsample_forward_output_lost"] = module.upsample_forward_output_lost
                if module.scale_factor is not None:
                    sf = module.scale_factor
                    stats["scale_factor_hw"] = (
                        (float(sf[-2]), float(sf[-1])) if isinstance(sf, tuple) else (float(sf), float(sf))
                    )
                self.geometry.module_stats[mod] = stats
            else:
                self.geometry.module_stats[mod] = self.geometry.module_stats[module]
                del self.geometry.module_stats[module]
        elif isinstance(module, StreamingLayerScale):
            mod = module.to_layer_scale()
            if module not in self.geometry.module_stats:
                stats = {}
                stats["grad_lost"] = module.grad_lost
                stats["output_stride"] = module.output_stride
                self.geometry.module_stats[mod] = stats
            else:
                self.geometry.module_stats[mod] = self.geometry.module_stats[module]
                del self.geometry.module_stats[module]
        elif isinstance(module, StreamingChannelLayerNorm):
            mod = module.to_channel_layer_norm()
            if module not in self.geometry.module_stats:
                stats = {}
                stats["grad_lost"] = module.grad_lost
                stats["output_stride"] = module.output_stride
                self.geometry.module_stats[mod] = stats
            else:
                self.geometry.module_stats[mod] = self.geometry.module_stats[module]
                del self.geometry.module_stats[module]
        elif isinstance(module, ReducerAdapter):
            return module.reducer
        for name, child in module.named_children():
            mod.add_module(name, self._reset_converted_modules(child))
        del module
        return mod
    def _reset_parameters_to_constant(self):
        for mod in self.stream_module.modules():
            if isinstance(mod, (torch.nn.Conv2d)):
                # to counter floating precision errors, we assign 1 to the weights and
                # normalize the output after the conv.
                kernel_h, kernel_w = mod.kernel_size
                fan_in = (mod.in_channels / mod.groups) * kernel_h * kernel_w
                fan_out = (mod.out_channels / mod.groups) * kernel_h * kernel_w
                scale = 1.0 / max(fan_in, fan_out)
                # Keep positive support geometry while preventing fan-in/fan-out
                # amplification during tile-statistics generation.
                torch.nn.init.constant_(mod.weight, scale)
                if mod.bias is not None:
                    torch.nn.init.constant_(mod.bias, 0)

        # Only BatchNorm has running statistics that can be frozen into a
        # deterministic affine-like transform while gathering tile statistics.
        # ChannelLayerNorm/LayerNorm computes per-sample channel statistics from
        # the current tensor, and its default affine parameters are already
        # weight=1 and bias=0; changing those parameters does not prevent
        # constant setup tensors from producing zero LayerNorm input gradients.
        for m in self.stream_module.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                if m.weight is not None:
                    m.weight.data.fill_(1)
                if m.bias is not None:
                    m.bias.data.zero_()
                if m.running_mean is not None:
                    m.running_mean.data.zero_()
                if m.running_var is not None:
                    m.running_var.data.fill_(1)
                m.eval()
    def _set_cudnn_flags(self, deterministic_flag, benchmark_flag):
        torch.backends.cudnn.deterministic = deterministic_flag
        torch.backends.cudnn.benchmark = benchmark_flag
    def _set_cudnn_flags_to_determistic(self):
        deterministic_flag = torch.backends.cudnn.deterministic
        benchmark_flag = torch.backends.cudnn.benchmark
        self._set_cudnn_flags(True, False)
        return deterministic_flag, benchmark_flag
    def _save_parameters(self):
        state_dict = self.stream_module.state_dict()
        state_dict = copy.deepcopy(state_dict)
        return state_dict
    def _restore_parameters(self, state_dict):
        self.stream_module.load_state_dict(state_dict)
    def _normalize_on_gpu(self, tile):
        tile_norm = tile.to(self.dtype)
        del tile
        tile_norm.div_(255)
        tile_norm.sub_(self.mean)
        tile_norm.div_(self.std)
        tile = tile_norm
        return tile
    def disable(self):
        """Disable the streaming hooks"""
        self._remove_hooks()
        self.stream_module = self._reset_converted_modules(self.stream_module)
    def enable(self):
        """Enable the streaming hooks"""
        self._remove_hooks()
        self._streaming_reducers = []
        self.stream_module = self._convert_modules_for_streaming(self.stream_module)
        self._add_hooks_for_streaming()
    def _add_hooks_for_statistics(self):
        def forw_lambda(module, inpt, outpt):
            self._forward_gather_statistics_hook(module, inpt, outpt)

        def back_lambda(module, grad_in, grad_out):
            return self._backward_gather_statistics_hook(module, grad_in, grad_out)

        self._add_hooks(forward_hook=forw_lambda, backward_hook=back_lambda)
    def _add_hooks_for_streaming(self):
        self.saliency_input_module = None
        if self.gather_input_gradient:

            def back_lambda(module, grad_in, grad_out):
                return self._backward_saliency_hook(module, grad_in, grad_out)

            for mod in self.stream_module.modules():
                if isinstance(mod, StreamingConv2d):
                    if mod.in_channels == 3:
                        self.saliency_input_module = mod
                        back_handle = mod.register_full_backward_hook(back_lambda)
                        self._hooks.append(back_handle)
                        # Saliency describes the model input, not later RGB-like feature maps.
                        break
    def _add_hooks(
        self,
        forward_hook,
        backward_hook,
        forward_modules=(
            torch.nn.Conv2d,
            torch.nn.MaxPool2d,
            torch.nn.AvgPool2d,
            torch.nn.Upsample,
            NeighborhoodAttention2D,
        ),
        back_modules=(torch.nn.Conv2d, torch.nn.MaxPool2d, torch.nn.Upsample, NeighborhoodAttention2D),
    ):
        for mod in self.stream_module.modules():
            register_forward = isinstance(mod, forward_modules) or _is_spatial_preserving_pointwise_module(mod)
            register_backward = back_modules and (isinstance(mod, back_modules) or _is_spatial_preserving_pointwise_module(mod))
            if register_forward:
                forw_handle = mod.register_forward_hook(forward_hook)
                self._hooks.append(forw_handle)
                if register_backward:
                    back_handle = mod.register_full_backward_hook(backward_hook)
                    self._hooks.append(back_handle)
    def _remove_hooks(self):
        for hook in self._hooks:
            hook.remove()
