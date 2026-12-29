"""Public entry point for configuring and executing a tiled model.
"""

from copy import deepcopy
import math
from types import MappingProxyType

import torch

from lightstream.core.geometry import H_DIM, W_DIM
from lightstream.core.outputs import _flatten_output_structure

from . import planning
from .assembly import OutputAssembly
from .lifecycle import _is_backward_streaming_module, bind_lifecycle
from .saliency import (
    initialize_input_saliency,
    register_input_saliency_hook,
)
from .state import ForwardState, tensor_version, validate_image_shape
from .tiled_backward import (
    ReplayHeads, ReplayInputs, _single_head_traversal, map_gradients, reset_replay_layer, run_backward_tile,
)
from .tiled_forward import assemble_outputs, bind_reducers, clear_tile_references


class StreamingEngine(torch.nn.Module):
    """Run a prepared model over an NCHW image in spatial tiles.

    Notes
    -----
    Forward stitches public spatial heads and aggregates reducers. Backward
    replays the tile coordinates to accumulate parameter gradients and optional
    input saliency. The engine retains the active forward traversal until
    backward or explicit release; inference mode releases retained tensors
    when forward finishes.
    """


    def __init__(
        self,
        stream_module,
        tile_shape,
        verbose=False,
        deterministic=False,
        saliency=False,
        diagnose_saliency_assembly=False,
        eps=None,
        copy_to_gpu=True,
        dtype=None,
        statistics_on_cpu=True,
        normalize_on_gpu=False,
        mean=None,
        std=None,
        state_dict=None,
        cache_only=False,
        *,
        registry=None,
    ):
        """Install the model using symbolic geometry for an NCHW tile.

        Parameters
        ----------
        stream_module : torch.nn.Module
            Untiled model. Preparation preserves parameter identities and device.
        tile_shape : tuple of int
            Positive NCHW dimensions. The spatial axes may differ.
        state_dict : dict, optional
            Supplied analytical tile cache. Strict mode requires a matching plan.
        statistics_on_cpu : bool, optional
            Compatibility placement check. False requires a CUDA model.
            Preparation never moves the model or executes an image.
        mean, std : sequence or torch.Tensor, optional
            One value per channel. When normalization is active the three-channel
            defaults require RGB. Pass both vectors for other input grids.
        registry : OperatorRegistry, optional
            Geometry and installation rules local to this preparation.

        Notes
        -----
        Direct construction binds a rank-local model and in-memory plan.
        Use prepare_streaming or StreamingConstructor.prepare_streaming_model
        for collective preparation and managed cache publication.
        """
        from lightstream._streaming_setup import _prepare_analytical

        if eps is not None:
            raise ValueError("eps was a measurement tolerance. Remove eps for analytical preparation.")
        if not isinstance(tile_shape, (tuple, list)):
            raise ValueError("tile_shape must contain four positive NCHW integers")
        shape = tuple(tile_shape)
        if len(shape) != 4 or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError("tile_shape must contain four positive NCHW integers")
        options = dict(
            verbose=verbose, deterministic=deterministic,
            saliency=saliency, diagnose_saliency_assembly=diagnose_saliency_assembly,
            copy_to_gpu=copy_to_gpu, dtype=dtype, statistics_on_cpu=statistics_on_cpu,
            normalize_on_gpu=normalize_on_gpu, mean=mean, std=std,
        )
        _prepare_analytical(
            stream_module, shape[-1], supplied_cache=state_dict, cache_only=cache_only,
            registry=registry, constructor_options=options, _direct_engine=self, _tile_shape=shape,
        )

    @classmethod
    def from_analytical(cls, model, tile_size, trace, bound, cache, **engine_options):
        """Install a verified analytical plan without measuring the model.

        Parameters
        ----------
        model : torch.nn.Module
            Original model from the same symbolic trace used for validation.
        tile_size : int or tuple of int
            Side length or (height, width) of an RGB tile in input pixels.
        trace : ResolvedTrace
            Current module identities and public output groups.
        bound : BoundForwardPlan
            Finalized geometry with live size providers for this trace.
        cache : dict
            Validated data-only plan for subsequent preparations.
        **engine_options
            Options for streaming execution and normalization.

        Returns
        -------
        StreamingEngine
            Installed engine. Call restore_analytical if publication fails.
        """
        engine = cls.__new__(cls)
        from lightstream.core.analytical_geometry.analysis import tile_pair
        engine._install_plan(model, (1, 3, *tile_pair(tile_size)), trace, bound, cache, engine_options)
        return engine

    def _install_plan(self, model, tile_shape, trace, bound, cache, options):
        """Install the current trace once, including rectangular and non-RGB tiles."""
        from .preparation import configure_analytical

        self._initialize_runtime(model, tile_shape, **options)
        object.__setattr__(self, "_analytical_reference", model)
        configure_analytical(self, trace, bound, cache)
        try:
            self._bind_lifecycle()
        except BaseException:
            self.restore_analytical()
            raise
        from lightstream.core.analytical_geometry.cache import _digest
        self._analytical_installed_plan_digest = _digest(cache["plan"])

    def _initialize_runtime(
        self,
        stream_module,
        tile_shape,
        verbose=False,
        deterministic=False,
        saliency=False,
        diagnose_saliency_assembly=False,
        copy_to_gpu=True,
        dtype=None,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
        mean=None,
        std=None,
    ):
        """Initialize engine options and replay state before plan installation."""
        super().__init__()
        self.stream_module = stream_module
        self.verbose = verbose
        self.deterministic = deterministic
        reference = next(stream_module.parameters(), None)
        if reference is None:
            reference = next(stream_module.buffers(), None)
        self.device = reference.device if reference is not None else torch.device("cpu")
        if reference is not None and (reference.is_floating_point() or reference.is_complex()):
            self.dtype = reference.dtype
        else:
            self.dtype = torch.get_default_dtype()
        if dtype is not None:
            self.dtype = dtype
        self.tile_shape = tile_shape
        self.diagnose_saliency_assembly = bool(diagnose_saliency_assembly)
        self.gather_input_gradient = bool(saliency)
        self.copy_to_gpu = copy_to_gpu

        self.should_normalize = normalize_on_gpu
        self.register_buffer(
            "mean", self._channel_constants("mean", mean, (0.485, 0.456, 0.406)), persistent=False,
        )
        self.register_buffer(
            "std", self._channel_constants("std", std, (0.229, 0.224, 0.225)), persistent=False,
        )

        self._analytical_installation = None
        self._saliency_hook_modes = {}
        self.debug_reducer_replay = False
        self.debug_forward_sentinel_check = False
        self.debug_backward_tile_alignment = False
        self._hooks = []
        self.saliency_input_module = None
        self._forward_state = ForwardState()
        self._bindings = None
        self._replay_layers = ()
        self._streaming_reducers = []

    def _channel_constants(self, name, supplied, defaults):
        """Own one C11 tensor per option on the execution device and dtype."""
        values = defaults if supplied is None else supplied
        if isinstance(values, torch.Tensor):
            data = values.detach().to(device=self.device, dtype=self.dtype, copy=True)
        else:
            data = torch.tensor(values, device=self.device, dtype=self.dtype)
        if self.should_normalize:
            channels = self.tile_shape[1]
            if tuple(data.shape) not in ((channels,), (channels, 1, 1), (1, channels, 1, 1)):
                raise ValueError(
                    f"{name} must supply one value for each of {channels} input channels. "
                    f"Received shape {tuple(data.shape)}. Supply matching mean and std "
                    "or disable normalization with normalize_on_gpu=False."
                )
        return data.reshape(-1, 1, 1)

    def _bind_lifecycle(self):
        """Cache the installed traversal for both passes outside the tile loop."""
        self._bindings = bind_lifecycle(self.stream_module)
        self._replay_layers = tuple(
            layer for layer in self.stream_module.modules() if _is_backward_streaming_module(layer)
        )

    def _apply(self, fn, recurse=True):
        """Permit controlled moves only while no image is awaiting replay."""
        policy = getattr(self, "_batch_norm_policy", None)
        if policy is not None and policy.active:
            self._forward_state.check_available()
            policy.guard()
            snapshot = policy.move_snapshot()
        result = super()._apply(fn, recurse=recurse)
        reference = next(self.stream_module.parameters(), None)
        if reference is None:
            reference = next(self.stream_module.buffers(), None)
        if reference is not None:
            self.device = reference.device
            if reference.is_floating_point() or reference.is_complex():
                self.dtype = reference.dtype
        if policy is not None and policy.active:
            policy.validate_move(snapshot)
            policy.refresh_buffers()
        return result

    def train(self, mode=True):
        """Propagate mode while keeping prepared BatchNorm modules frozen."""
        super().train(mode)
        policy = getattr(self, "_batch_norm_policy", None)
        if policy is not None:
            policy.train(mode)
        return self

    def enable(self):
        """Rebind callbacks after switching to specialized layers."""
        self._forward_state.check_available()
        from .preparation import install_analytical

        if self._analytical_installation is not None:
            return
        policy = getattr(self, "_batch_norm_policy", None)
        if policy is not None:
            from .batch_norm import FrozenBatchNorm
            warned = policy.warned
            policy = FrozenBatchNorm(self.stream_module)
            policy.warned = warned
            self._batch_norm_policy = policy
        try:
            install_analytical(self)
        except BaseException:
            if policy is not None:
                policy.restore(failed=True)
            raise
        try:
            self._bind_lifecycle()
            if policy is not None:
                policy.commit()
        except BaseException:
            self.disable()
            if policy is not None:
                policy.restore(failed=True)
            raise

    def disable(self):
        """Require pending replay to finish before changing registrations."""
        self._forward_state.check_available()
        self.restore_analytical()

    def restore_analytical(self):
        """Return the original model and drop outgoing installation bindings."""
        self._forward_state.check_available()
        self._bindings = None
        self._replay_layers = ()
        policy = getattr(self, "_batch_norm_policy", None)
        if policy is not None:
            policy.restore()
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

    def get_tile_cache(self):
        """Return a detached copy of the validated analytical plan."""
        return deepcopy(self.analytical_cache)

    def load_tile_cache(self, state):
        """Validate cached geometry and enable the corresponding streaming layers.

        Parameters
        ----------
        state : dict
            Data returned by a compatible engine's ``get_tile_cache()``.
            Analytical reload validates the saved native trace and requires
            the same plan as the current installation. Prepare the native
            model again to change the graph, tile size or provider rules.

        Raises
        ------
        RuntimeError
            If an image is active or awaiting replay.
        ValueError
            If validation fails, the registrations changed or the analytical
            plan differs from the one already bound to this engine.

        Notes
        -----
        A strict reload rejects measured cache data. To migrate, use normal
        preparation on the restored model and keep the returned analytical plan.
        """
        self._forward_state.check_available()
        if type(state) is dict and "engine_cache_version" in state:
            raise ValueError("Retired measured cache. Prepare again with cache_only=False.")
        # Reload is restricted to the already-installed plan. The saved
        # reference trace is used because tracing streaming layers would
        # describe different operators. Re-prepare after topology changes.
        from lightstream.core.analytical_geometry.cache import _digest, decode_analytical_cache

        transaction = self._analytical_installation
        if transaction is not None:
            if (self.stream_module is not transaction.root or any(
                    parent._modules.get(name) is not replacement
                    for parent, name, _, replacement in transaction._changes)):
                raise ValueError("Analytical model registrations changed; restore and re-prepare the model")
        elif self.stream_module is not self._analytical_reference:
            raise ValueError("Analytical model root changed; restore and re-prepare the model")
        bound = decode_analytical_cache(
            state, self.analytical_trace, (), tuple(self.tile_shape[-2:]), self.tile_shape[1],
        )
        if _digest(state["plan"]) != self._analytical_installed_plan_digest:
            raise ValueError("Analytical cache geometry differs from the installed plan")
        cache = deepcopy(state)
        if transaction is None:
            # install_analytical rolls back partial installation on failure.
            self.enable()
        self.analytical_plan = bound
        self.analytical_cache = cache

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
            planned tile shape.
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


    def inspect_image(self, image_shape):
        """Describe a prospective image traversal without retaining an image.

        Parameters
        ----------
        image_shape : tuple of int
            Positive NCHW dimensions, including the prepared channel count.

        Returns
        -------
        ImageInspection
            Read-only plan, output sizes, nominal step and valid head windows.
            Iterate ``inspection.plan`` for input origins and boundary flags.
            Windows precede overlap ownership and masks, in internal head order.

        Notes
        -----
        Inspection evaluates size rules but neither runs the model nor changes
        the active image. Recorded replay can differ for standalone backward;
        use ``replay_origins`` while an image is pending for its exact starts.
        """
        from types import SimpleNamespace

        shape = tuple(image_shape)
        validate_image_shape(shape, self.tile_shape[1])
        if any(type(value) is not int for value in shape):
            raise ValueError("image_shape must contain integer NCHW dimensions")
        image = SimpleNamespace(shape=shape)
        plan, heights, widths = self._plan_image(image)
        losses = tuple((int(loss.top), int(loss.left), int(loss.bottom), int(loss.right))
                       for loss in self.geometry.tile_output_lost_all)
        # At most two extents per axis occur: a full tile and the snapped
        # final tile. Resolve their head sizes now, keeping the view data-only.
        def extents(size, tile, count, alignment):
            if count == 1:
                return (min(size, tile),)
            edge = max(size - tile, 0)
            last = min(math.ceil(edge / alignment) * alignment, size - 1)
            return tuple(sorted({tile, min(tile, size - last)}))

        tile_sizes = tuple(
            ((height, width), self.analytical_plan.output_sizes((height, width)))
            for height in extents(plan.image_height, plan.tile_height, plan.n_rows, plan.alignment[0])
            for width in extents(plan.image_width, plan.tile_width, plan.n_cols, plan.alignment[1])
        )
        return planning.ImageInspection(
            plan, tuple(zip(heights, widths)), self.output_strides, losses, tile_sizes,
        )

    @property
    def replay_origins(self):
        """Return pending forward starts for replay, in input pixels.

        Each item is ``(y, x, sides)``. The immutable snapshot holds no image
        tensors. It is empty after replay, release, or inference-mode forward.
        """
        return tuple(self._forward_state.tiles)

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
        if state.phase not in ("idle", "pending"):
            raise RuntimeError("Cannot release an active forward or cleanup")
        self._close_forward_state()

    def _close_forward_state(self, error=None):
        """Close the current owner once, preserving any earlier traversal error."""
        try:
            self._forward_state.close(error)
        finally:
            self._forward_state = ForwardState()

    def _assembly(self):
        """Supply geometry and a single live image to both passes."""
        groups = ()
        if getattr(self, "analytical_plan", None) is not None:
            groups = self.analytical_trace.head_groups
            groups = tuple(
                (group, adapter)
                for group, (_, adapter, _, _) in zip(groups, self.analytical_outputs)
            )
        return OutputAssembly(
            state=self._forward_state, geometry=self.geometry,
            device=getattr(self, "device", None), dtype=getattr(self, "dtype", None),
            reducers=getattr(self, "_streaming_reducers", ()), groups=groups,
            debug_forward_sentinel_check=getattr(self, "debug_forward_sentinel_check", False),
        )

    def _evaluation_state(self):
        """Record evaluation modes and registered tensor identities and versions."""
        modes = tuple(
            (name, id(module), module.training)
            for name, module in self.stream_module.named_modules()
        )
        tensors = (
            *self.stream_module.named_parameters(), *self.stream_module.named_buffers(),
            ("mean", self.mean), ("std", self.std),
        )
        if any(value.is_inference() for _, value in tensors):
            # Unversioned state cannot prove that a second read is equivalent.
            return None
        versions = tuple(
            (name, id(value), tensor_version(value), value.device, value.dtype, value.requires_grad)
            for name, value in tensors
        )
        return modes, versions

    def forward(self, image, result_on_cpu=False, mask=None, validate_input_alignment=False):
        """Stream one image and reconstruct the model's structured outputs.

        Parameters
        ----------
        image : torch.Tensor
            Full NCHW input image.
        result_on_cpu : bool, optional
            Materialize results on CPU. Otherwise use the model device.
        mask : torch.Tensor or None, optional
            Reducer selection mask of shape (H, W), (N, H, W), or (N, C, H, W).
            Spatial dimensions must match each reducer's full output grid unless
            that reducer enables nearest-neighbor mask resizing.
        validate_input_alignment : bool, optional
            Check H and W against the model's internal input lattice before tiling.

        Returns
        -------
        torch.Tensor, tuple, list or dict
            Stitched spatial tensors and finalized reducer tensors in the model's
            public output structure.

        Notes
        -----
        Records tile starts, reducer head mappings, and masks for backward replay.
        Inference mode closes the image after stitching. Even under no_grad,
        manual backward remains possible. Call release_slide_state() to discard
        an unwanted replay before beginning a different image.
        """
        policy = getattr(self, "_batch_norm_policy", None)
        if policy is not None:
            moved = policy.guard(allow_buffer_change=self._forward_state.phase == "idle")
            if moved:
                reference = next(self.stream_module.parameters(), None)
                if reference is None:
                    reference = next(self.stream_module.buffers(), None)
                self.device = reference.device
                if reference.is_floating_point() or reference.is_complex():
                    self.dtype = reference.dtype
                self.mean = self.mean.to(device=self.device, dtype=self.dtype)
                self.std = self.std.to(device=self.device, dtype=self.dtype)
        validate_image_shape(image.shape, self.tile_shape[1])
        if self._bindings is None:
            raise RuntimeError("Enable the streaming engine before forwarding an image")
        if validate_input_alignment or self.geometry.requires_aligned_input:
            self.validate_input_alignment(image)

        # no_grad is also used before manual replay. Only a completed,
        # equivalent evaluation read can replace the matching pending image.
        repeat_key = None
        if (not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                and not self.stream_module.training and not image.requires_grad
                and not image.is_inference()
                and (mask is None or (not mask.is_inference() and not mask.requires_grad))):
            evaluation_state = self._evaluation_state()
            if evaluation_state is not None:
                repeat_key = (
                    result_on_cpu, validate_input_alignment, tensor_version(mask), self.device,
                    self.dtype, self.copy_to_gpu, self.should_normalize, self.gather_input_gradient,
                    self.diagnose_saliency_assembly, self.debug_reducer_replay, evaluation_state,
                )
        previous = self._forward_state
        if previous.can_replace(image, mask, repeat_key):
            self.release_slide_state()
        else:
            previous.check_available()

        state = ForwardState(phase="forward", repeat_key=repeat_key, source_shape=tuple(image.shape))
        self._forward_state = state
        try:
            initialize_input_saliency(self, image)
            state.active_source_image = image
            state.active_source_image_version = tensor_version(image)
            state.mask_version = tensor_version(mask)
            if self.copy_to_gpu:
                image = image.to(self.device, non_blocking=True)
            state.image = state.active_reducer_mask_image = image
            state.active_reducer_mask = mask
            state.result_device = torch.device("cpu") if result_on_cpu else self.device
            plan, state.output_heights, state.output_widths = self._plan_image(image)
            state.open_image(self._bindings, plan)
            bind_reducers(state, self._streaming_reducers)
            with state.bindings.pass_(state.plan, "forward"):
                output = assemble_outputs(
                    self._assembly(), state, self._evaluate_tile,
                    debug_replay=self.debug_reducer_replay,
                )
            # Retain exact public extents, including reducers whose output
            # channels may differ from their first input. Store only shapes.
            leaves, _ = _flatten_output_structure(output)
            state.public_shapes = tuple(tuple(leaf.shape) for leaf in leaves)
            state.dense_claimed_boxes.clear()
        except BaseException as error:
            self._close_forward_state(error)
            raise
        if torch.is_inference_mode_enabled():
            self._close_forward_state()
        else:
            state.phase = "pending"
        return output

    def backward(self, image, grad, mask=None):
        """Replay the matching forward tiles and accumulate gradients in place.

        Parameters
        ----------
        image : torch.Tensor
            Original NCHW input or an equal copy on the same device with the
            same dtype. Keep the original image and mask unmodified until
            replay. Comparing copies can synchronize the device.
        grad : torch.Tensor, tuple, list or dict
            Output gradients matching the structure of the public forward result.
            Spatial heads use their full NCHW grid; reducer heads use (N, C, 1, 1).
        mask : torch.Tensor or None, optional
            Reducer mask in the same format as forward. When omitted, replay uses
            the stored forward mask.

        Notes
        -----
        Adds to model parameter gradients and, when enabled, the CPU
        saliency map. A completed backward releases retained image, mask, and
        reducer state. Invalid recorded inputs leave the delayed image available
        for correction. Once replay starts, an error discards its one-shot
        statistics. Discard partial parameter gradients before retrying a step.

        For standalone spatial callers without a recorded pass, the original
        single-head edge alignment and multi-head grid remain available.
        Reducer heads require statistics from a preceding forward.
        """
        policy = getattr(self, "_batch_norm_policy", None)
        if policy is not None:
            policy.guard()
        state = self._forward_state
        if state.phase == "pending":
            state.validate_replay_inputs(image, mask)
        elif state.phase == "idle":
            validate_image_shape(image.shape, self.tile_shape[1])
            if self._bindings is None:
                raise RuntimeError("Enable the streaming engine before replay")
        else:
            raise RuntimeError(f"Cannot replay during {state.phase}")

        state.phase = "backward"
        try:
            if state.plan is None:
                initialize_input_saliency(self, image)
            context = self._prepare_replay(state, image, grad, mask)
            planning._log_backward_tile_starts(state.tiles)
            with state.bindings.pass_(state.plan, "backward"), torch.enable_grad():
                for reducer, payload in state.reducer_states.items():
                    reducer.bind_run_state(payload)
                    reducer.start_backward_replay()
                self._replay_tiles(state, context)
                if self.debug_reducer_replay:
                    for idx, reducer in state.reducer_head_map.items():
                        reducer.validate_backward_replay_consumed(head_idx=idx)
        except BaseException as error:
            self._close_forward_state(error)
            raise
        self._close_forward_state()

    def _prepare_replay(self, state, image, grad, mask):
        """Map every public gradient before consuming any reducer statistics."""
        # Register every reset before the first potentially failing replay
        # operation. ExitStack runs all of them after end_pass and before
        # releasing reducer payloads, even if a sibling's reset also fails.
        for layer in self._replay_layers:
            state.cleanup.callback(reset_replay_layer, layer)
        assembly = self._assembly()
        assembly._validate_reducer_lifecycle_for_backward()
        indices = assembly._public_output_indices()
        if state.plan is None:
            state.output_heights, state.output_widths = self._compute_full_output_sizes(image)
            shapes = {
                idx: (image.shape[0], self.geometry.tile_output_shapes[idx][1],
                      state.output_heights[idx], state.output_widths[idx])
                for idx in indices
            }
        else:
            shapes = dict(zip(indices, state.public_shapes))
        internal_grad_tensors = map_gradients(
            grad, self.geometry.output_spec, indices, shapes, state.reducer_head_map,
            len(self.geometry.tile_output_shapes),
        )

        if self.copy_to_gpu:
            image = (state.active_reducer_mask_image
                     if image is state.active_source_image
                     and tensor_version(image) == state.active_source_image_version
                     and state.active_reducer_mask_image is not None
                     else image.to(self.device, non_blocking=True))
        if mask is not None:
            if mask is not state.active_reducer_mask or state.active_reducer_mask_image is not image:
                state.active_reducer_mask = mask
                state.active_reducer_mask_image = image
                state.normalized_reducer_mask = None
                state.prepared_reducer_domain_masks.clear()
        elif state.active_reducer_mask_image is None:
            state.active_reducer_mask_image = image

        if state.plan is None:
            # Standalone spatial replay historically aligns a single head on
            # the output grid, while multiple heads share the forward step.
            if len(internal_grad_tensors) == 1:
                plan, tiles = _single_head_traversal(
                    self.geometry, self._compute_internal_alignment(),
                    image, internal_grad_tensors, *self.tile_shape[-2:],
                    debug=self.debug_backward_tile_alignment,
                )
                state.tiles = tiles
            else:
                plan, _, _ = self._plan_image(image)
                state.tiles.extend(plan)
            state.open_image(self._bindings, plan)
        if not state.tiles or not state.tiles[-1][2].right or not state.tiles[-1][2].bottom:
            raise RuntimeError("Incomplete backward traversal at the bottom-right image edge")

        # Each head owns each query once. Autograd still sums contributions
        # through all overlapping input halos, including both residual paths.
        return ReplayInputs(
            image=image,
            grad_tensors=internal_grad_tensors,
            heads=ReplayHeads(assembly, self.tile_shape),
        )

    def _replay_tiles(self, state, context):
        """Use the exact recorded starts and keep each tile open through autograd."""
        for index, (y, x, sides) in enumerate(state.tiles):
            state.replay_index = index + 1
            with state.bindings.tile(state.tile_context(index, y, x, sides)):
                try:
                    self._run_backward_tile(context, y, x, sides)
                finally:
                    clear_tile_references(self._streaming_reducers)

    def _run_backward_tile(self, backward_ctx, input_y, input_x, sides):
        """Delegate one replay tile while retaining the engine callback hook."""
        run_backward_tile(self, backward_ctx, input_y, input_x, sides)

    def _plan_image(self, image):
        """Bind the tile grid directly to the plan's origin alignment and safe step."""
        geometry = self.analytical_plan.geometry
        return planning.bind_image(
            image, self.tile_shape, self._compute_full_output_sizes(image),
            geometry.safe_step, geometry.required_input_alignment,
        )

    def _evaluate_tile(self, context):
        """Transfer and normalize one NCHW view, then flatten the raw payloads."""
        box = context.input_box
        tile = self._forward_state.image[:, :, box.y:box.y + box.height, box.x:box.x + box.width]
        if not self.copy_to_gpu:
            tile = tile.to(self.device, non_blocking=True)
        if self.should_normalize:
            tile = self._normalize_on_gpu(tile)
        outputs, _ = _flatten_output_structure(self.stream_module(tile))
        return outputs

    def _compute_full_output_sizes(self, image):
        """Evaluate live size rules once per call in internal payload order."""
        sizes = self.analytical_plan.output_sizes(tuple(image.shape[-2:]))
        heights, widths = zip(*sizes)
        return list(heights), list(widths)

    def _compute_internal_alignment(self):
        """Return the common tile-origin period in input pixels."""
        return self.analytical_plan.geometry.required_input_alignment

    def _compute_valid_input_step(self, valid_output_heights, valid_output_widths):
        """Use the step already aligned across all analytical payloads."""
        return self.analytical_plan.geometry.safe_step

    def _compute_internal_safe_input_step(self):
        """Return the common replay-safe analytical step, in input pixels."""
        return self.analytical_plan.geometry.safe_step

    def _compute_valid_output_sizes(self):
        """Return valid tile extents in each output head's pixels."""
        return planning.compute_valid_output_sizes(self.geometry)

    def _register_input_saliency_hook(self):
        """Install the observer belonging to the current streaming model."""
        register_input_saliency_hook(self)

    def _normalize_on_gpu(self, tile):
        """Normalize a private tile copy, preserving the source image for replay.

        Parameters
        ----------
        tile : torch.Tensor
            Input tile in NCHW layout.
        """
        tile_norm = tile.to(device=self.device, dtype=self.dtype, copy=True)
        del tile
        tile_norm.div_(255)
        tile_norm.sub_(self.mean)
        tile_norm.div_(self.std)
        return tile_norm

    def _remove_hooks(self):
        """Remove every engine-owned hook and clear its handle list.
        """
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
