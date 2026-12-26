"""Measure model geometry, install streaming layers, and restore model state on failure.

Configuration temporarily changes model state and hooks; failure restores the caller-owned module tree.
"""

from ._shared import (ChannelLayerNorm, NeighborhoodAttention2D, StreamingMerge,
                      _is_spatial_preserving_pointwise_module, copy, torch)
from lightstream.core.reducers import AdditiveReducer
from .layer_conversion import convert_modules_for_streaming, reset_converted_modules

class ModelConfigurationMixin:
    """Measure and configure the model for tiled execution.
    """

    def _print_verbose(self, *args: object, **kwargs: object) -> None:
        """Print the supplied arguments only when verbose setup reporting is enabled.
        """
        if self.verbose:
            print(*args, **kwargs)

    def _configure(self):
        # Save current model and cudnn flags, since we need to change them and restore later
        """Measure the model and install streaming layers, rolling back if any stage fails.
        """
        (original_root, state_dict, original_modules, original_registrations,
         original_gradients) = self._snapshot_configuration()
        (
            old_deterministic_flag,
            old_benchmark_flag,
        ) = self._set_cudnn_flags_to_determistic()
        previous_grad_enabled = torch.is_grad_enabled()
        original_device = self.device
        try:
            self._measure_geometry()
            self._restore_measured_model(state_dict, original_modules, original_device)
            self._capture_public_output_spec()
            self._streaming_reducers = []
            self.stream_module = convert_modules_for_streaming(
                self.stream_module, self.geometry, self._streaming_reducers
            )
            self.geometry.required_input_alignment = self._compute_internal_alignment()
            self._register_input_saliency_hook()

            # Remove temporary data
            self._saved_tensors = {}
            del self._stats_per_grad_fn

            # Zero the gradients
            for param in self.stream_module.parameters():
                if param.grad is not None:
                    param.grad.data.zero_()

        except BaseException:
            self._rollback_configuration(
                original_root, original_modules, original_registrations,
                original_gradients, state_dict, original_device
            )
            raise
        finally:
            self._set_cudnn_flags(old_deterministic_flag, old_benchmark_flag)
            torch.set_grad_enabled(previous_grad_enabled)

    def _snapshot_configuration(self):
        """Capture model identities and values needed to undo configuration.

        Returns
        -------
        tuple
            Root, state dictionary, child/mode registrations, parameter/buffer
            registrations and original gradient objects with their values.
        """
        original_root = self.stream_module
        state_dict = self._save_parameters()
        original_modules = []
        original_registrations = []
        flag_names = ("_streaming_passthrough", "_streaming_statistics_passthrough",
                      "_streaming_statistics_mode")
        for module in self.stream_module.modules():
            original_modules.append((module, dict(module._modules), module.training))
            flags = {}
            for name in flag_names:
                flags[name] = (hasattr(module, name), getattr(module, name, None))
            original_registrations.append((
                module, dict(module._parameters), dict(module._buffers),
                module._is_full_backward_hook, flags,
            ))
        original_gradients = []
        for parameter in self.stream_module.parameters():
            gradient = parameter.grad
            value = None if gradient is None else gradient.detach().clone()
            original_gradients.append((parameter, gradient, value))
        return (original_root, state_dict, original_modules,
                original_registrations, original_gradients)

    def _rollback_configuration(self, original_root, original_modules,
                                original_registrations, original_gradients,
                                state_dict, original_device):
        """Restore the caller's model after any configuration failure."""
        self._set_streaming_merge_statistics_mode(False)
        self._remove_hooks()
        self.saliency_input_module = None
        self._saved_tensors = {}
        if hasattr(self, "_stats_per_grad_fn"):
            del self._stats_per_grad_fn
        self.stream_module = original_root
        for module, children, training in original_modules:
            module._modules.clear()
            module._modules.update(children)
            module.training = training
        if self.statistics_on_cpu:
            self.stream_module = self.stream_module.to(original_device)
            self.device = original_device
        for module, parameters, buffers, hook_marker, flags in original_registrations:
            module._parameters.clear()
            module._parameters.update(parameters)
            module._buffers.clear()
            module._buffers.update(buffers)
            module._is_full_backward_hook = hook_marker
            for name, (existed, value) in flags.items():
                if existed:
                    setattr(module, name, value)
                elif hasattr(module, name):
                    delattr(module, name)
        self._restore_parameters(state_dict)
        for parameter, gradient, value in original_gradients:
            parameter.grad = gradient
            if gradient is not None:
                with torch.no_grad():
                    gradient.copy_(value)

    def _measure_geometry(self):
        """Measure forward and backward tile geometry using temporary model state."""
        self._reset_parameters_to_constant()
        self._add_hooks_for_statistics()
        self._set_reducer_passthrough(True)
        self._set_channel_layer_norm_statistics_passthrough(True)
        self._stats_per_grad_fn = {}
        if self.statistics_on_cpu:
            self.stream_module = self.stream_module.cpu()
            self.device = torch.device("cpu")
        tile = torch.ones(self.tile_shape, dtype=self.dtype, requires_grad=True, device=self.device)
        self._set_streaming_merge_statistics_mode(True)
        try:
            self._gather_forward_statistics(tile)
            self._print_verbose("")
            self._gather_backward_statistics(tile)
        finally:
            self._set_streaming_merge_statistics_mode(False)

    def _restore_measured_model(self, state_dict, original_modules, original_device):
        """Remove measurement state before inspecting the public output."""
        if self.statistics_on_cpu:
            self.stream_module = self.stream_module.to(original_device)
            self.device = original_device
        self._remove_hooks()
        self._set_reducer_passthrough(False)
        self._set_channel_layer_norm_statistics_passthrough(False)
        self._restore_parameters(state_dict)
        for module, _, training in original_modules:
            module.training = training

    def _capture_public_output_spec(self) -> None:
        """Capture user-facing output structure with reducers in normal (non-passthrough) mode."""
        spec_tile = torch.ones(self.tile_shape, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            output = self.stream_module(spec_tile)
        _, output_spec = self._flatten_output_structure(output)
        self.geometry.output_spec = output_spec

    def _set_reducer_passthrough(self, enabled: bool):
        """Toggle reducer passthrough while measuring spatial support.

        Parameters
        ----------
        enabled : bool
            Whether to enable the temporary mode.
        """
        for mod in self.stream_module.modules():
            if isinstance(mod, AdditiveReducer):
                mod._streaming_passthrough = enabled

    def _set_streaming_merge_statistics_mode(self, enabled: bool):
        """Toggle the measurement mode of every streaming merge.

        Parameters
        ----------
        enabled : bool
            Whether to enable the temporary mode.
        """
        for mod in self.stream_module.modules():
            if isinstance(mod, StreamingMerge):
                mod._streaming_statistics_mode = enabled

    def _set_channel_layer_norm_statistics_passthrough(self, enabled: bool):
        """Toggle channel normalization passthrough during measurement.

        Parameters
        ----------
        enabled : bool
            Whether to enable the temporary mode.
        """
        for mod in self.stream_module.modules():
            if isinstance(mod, ChannelLayerNorm):
                mod._streaming_statistics_passthrough = enabled

    def _reset_parameters_to_constant(self):
        """Set temporary convolution and batch-normalization values for stable support measurement.
        """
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
        """Set the process-wide cuDNN deterministic and benchmark flags.

        Parameters
        ----------
        deterministic_flag : bool
            cuDNN deterministic setting to restore.
        benchmark_flag : bool
            cuDNN benchmark setting to restore.
        """
        torch.backends.cudnn.deterministic = deterministic_flag
        torch.backends.cudnn.benchmark = benchmark_flag

    def _set_cudnn_flags_to_determistic(self):
        """Save the cuDNN flags and select deterministic measurement settings.
        """
        deterministic_flag = torch.backends.cudnn.deterministic
        benchmark_flag = torch.backends.cudnn.benchmark
        self._set_cudnn_flags(True, False)
        return deterministic_flag, benchmark_flag

    def _save_parameters(self):
        """Deep-copy model parameters and buffers before temporary measurement changes.
        """
        state_dict = self.stream_module.state_dict()
        state_dict = copy.deepcopy(state_dict)
        return state_dict

    def _restore_parameters(self, state_dict):
        """Load the saved parameter and buffer values into the current model.

        Parameters
        ----------
        state_dict : dict
            Saved parameter and buffer values.
        """
        self.stream_module.load_state_dict(state_dict)

    def _normalize_on_gpu(self, tile):
        """Normalize a private tile copy, preserving the source image for replay.

        Parameters
        ----------
        tile : torch.Tensor
            Input tile in NCHW layout.
        """
        tile_norm = tile.to(self.dtype, copy=True)
        del tile
        tile_norm.div_(255)
        tile_norm.sub_(self.mean)
        tile_norm.div_(self.std)
        tile = tile_norm
        return tile

    def disable(self):
        """Disable the streaming hooks"""
        if self.analytical_plan is not None:
            self.restore_analytical()
            return
        self._remove_hooks()
        self.saliency_input_module = None
        self.stream_module = reset_converted_modules(self.stream_module, self.geometry)

    def enable(self):
        """Enable the streaming hooks"""
        if self.analytical_plan is not None:
            from .analytical_setup import install_analytical

            install_analytical(self)
            return
        self._remove_hooks()
        self._streaming_reducers = []
        self.stream_module = convert_modules_for_streaming(self.stream_module, self.geometry, self._streaming_reducers)
        self._register_input_saliency_hook()

    def restore_analytical(self):
        """Return the original root after disabling or aborting publication.

        The transaction also restores child aliases when the specialized
        root and the reference root are the same module. Repeated cleanup
        after an installation failure is safe.
        """
        transaction = self._analytical_installation
        if transaction is None:
            return self.stream_module
        try:
            self._remove_hooks()
            for module, mode in self._saliency_hook_modes.items():
                if not module._backward_hooks:
                    module._is_full_backward_hook = mode
            self._saliency_hook_modes.clear()
            self.saliency_input_module = None
        finally:
            try:
                transaction.restore()
            finally:
                self.stream_module = transaction.original
                self._analytical_installation = None
                self.analytical_outputs = ()
                self._streaming_reducers = []
                self._forward_state.reducer_head_map.clear()
                self._forward_state.reducer_input_indices.clear()
        return self.stream_module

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
        """Register measurement forward and backward hooks on supported spatial layers.

        Parameters
        ----------
        forward_hook : callable
            Callback registered for forward outputs.
        backward_hook : callable
            Callback registered for backward gradients.
        forward_modules : tuple of type
            Module types eligible for forward hooks.
        back_modules : tuple of type
            Module types eligible for backward hooks.
        """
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
        """Remove every engine-owned hook and clear its handle list.
        """
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
