"""Public entry point for configuring and executing a tiled model.
"""

from copy import deepcopy
import math
from types import MappingProxyType

import torch

from lightstream.core.geometry import Box, H_DIM, W_DIM
from lightstream.core.outputs import _flatten_output_structure

from . import planning, tile_cache
from .assembly import OutputAssembly
from .layer_conversion import convert_modules_for_streaming, reset_converted_modules
from .lifecycle import _is_backward_streaming_module, bind_lifecycle
from .model_tile_geometry import ModelTileGeometry
from .saliency import (
    backward_saliency_hook,
    capture_input_gradient,
    initialize_input_saliency,
    register_input_saliency_hook,
)
from .state import ForwardState, tensor_version, validate_image_shape
from .tile_geometry_measurement import GeometryProbe
from .tiled_backward import (
    ReplayHeads, ReplayInputs, _single_head_traversal, map_gradients, replay_heads, reset_replay_layer,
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
        eps=1e-5,
        copy_to_gpu=True,
        dtype=None,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
        mean=None,
        std=None,
        state_dict=None,
        cache_only=False,
    ):
        """Configure the caller's model for tiled execution.

        Parameters
        ----------
        stream_module : torch.nn.Module
            Model containing the layers to stream. Its first parameter supplies
            the default device and dtype. Supported children may be replaced
            in place after probing or loading cached geometry.
        tile_shape : tuple of int
            Setup tile shape (N, C, H, W). H and W also size runtime tiles.
        verbose : bool, optional
            Print probe progress and layer statistics during fresh configuration.
        deterministic : bool, optional
            Retained engine option. Fresh probing temporarily enables
            deterministic cuDNN behavior and disables benchmarking, then
            restores the previous backend settings.
        saliency : bool, optional
            Accumulate input-gradient contributions during backward.
        diagnose_saliency_assembly : bool, optional
            Retain additional saliency placement metadata and candidate maps
            when saliency is enabled.
        eps : float, optional
            Relative tolerance used to identify valid probe support.
        copy_to_gpu : bool, optional
            Transfer the full image to the model device before processing.
            Otherwise the engine transfers each tile as needed.
        dtype : torch.dtype, optional
            Override the dtype of probes, output buffers, and normalization.
        statistics_on_cpu : bool, optional
            Run the fresh geometry probe on CPU and restore the model device
            before sampling its public output structure.
        normalize_on_gpu : bool, optional
            Convert each tile to engine dtype, divide its pixel values by 255,
            then apply channel-wise mean and standard deviation.
        mean, std : sequence of float or torch.Tensor, optional
            Per-channel normalization values broadcast across an NCHW tile.
            Sequences are reshaped to (C, 1, 1).
        state_dict : dict, optional
            Versioned tile geometry cache. A compatible cache supplies geometry
            without probing; incompatible and absent caches trigger measurement.
        """
        self._initialize_runtime(
            stream_module, tile_shape, verbose=verbose, deterministic=deterministic,
            saliency=saliency, diagnose_saliency_assembly=diagnose_saliency_assembly,
            eps=eps, copy_to_gpu=copy_to_gpu, dtype=dtype,
            statistics_on_cpu=statistics_on_cpu, normalize_on_gpu=normalize_on_gpu,
            mean=mean, std=std,
        )
        self.geometry = ModelTileGeometry()
        if cache_only and not tile_cache.is_valid(state_dict, stream_module):
            raise ValueError("Invalid tile cache; cache-only engine cannot measure geometry")
        if tile_cache.is_compatible(state_dict):
            self.load_tile_cache(state_dict)
        else:
            self._configure()
        if self._bindings is None:
            self._bind_lifecycle()

    @classmethod
    def from_analytical(cls, model, tile_size, trace, bound, cache, **engine_options):
        """Install a verified analytical plan without measuring the model.

        Parameters
        ----------
        model : torch.nn.Module
            Original model from the same symbolic trace used for validation.
        tile_size : int
            Side length of the RGB tile in input pixels.
        trace : ResolvedTrace
            Current module identities and public output groups.
        bound : BoundForwardPlan
            Finalized geometry with live size providers for this trace.
        cache : dict
            Validated data-only plan for subsequent preparations.
        **engine_options
            Runtime options accepted by the measured constructor.

        Returns
        -------
        StreamingEngine
            Installed engine. Call restore_analytical if publication fails.
        """
        from .preparation import configure_analytical

        # Both routes call nn.Module.__init__ in _initialize_runtime. The
        # measured constructor also owns cache loading and probe selection.
        engine = cls.__new__(cls)
        engine._initialize_runtime(model, (1, 3, tile_size, tile_size), **engine_options)
        object.__setattr__(engine, "_analytical_reference", model)
        configure_analytical(engine, trace, bound, cache)
        try:
            engine._bind_lifecycle()
        except BaseException:
            engine.restore_analytical()
            raise
        from lightstream.core.analytical_geometry.cache import _digest
        engine._analytical_installed_plan_digest = _digest(cache["plan"])
        return engine

    def _initialize_runtime(
        self,
        stream_module,
        tile_shape,
        verbose=False,
        deterministic=False,
        saliency=False,
        diagnose_saliency_assembly=False,
        eps=1e-5,
        copy_to_gpu=True,
        dtype=None,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
        mean=None,
        std=None,
    ):
        """Initialize common engine options and state before either setup path."""
        super().__init__()
        self.stream_module = stream_module
        self.verbose = verbose
        self.deterministic = deterministic
        self.eps = eps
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
        self.statistics_on_cpu = statistics_on_cpu

        if mean is not None and not isinstance(mean, torch.Tensor):
            mean = torch.Tensor(mean)[:, None, None]

        if std is not None and not isinstance(std, torch.Tensor):
            std = torch.Tensor(std)[:, None, None]

        self.mean = mean if mean is not None else torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = std if std is not None else torch.tensor([0.229, 0.224, 0.225])[:, None, None]

        self.should_normalize = normalize_on_gpu

        self.analytical_plan = None
        self._analytical_installation = None
        self._saliency_hook_modes = {}
        self._saved_tensors = {}
        self.debug_reducer_replay = False
        self.debug_forward_sentinel_check = False
        self.debug_backward_tile_alignment = False
        self._hooks = []
        self.saliency_input_module = None
        self._forward_state = ForwardState()
        self._bindings = None
        self._location_layers = ()
        self._replay_layers = ()
        self._streaming_reducers = []

    def _bind_lifecycle(self):
        """Cache the installed traversal for both passes outside the tile loop."""
        self._bindings, self._location_layers = bind_lifecycle(self.stream_module)
        self._replay_layers = tuple(
            layer for layer in self.stream_module.modules() if _is_backward_streaming_module(layer)
        )

    def enable(self):
        """Rebind callbacks after switching to specialized layers."""
        self._forward_state.check_available()
        if self.analytical_plan is not None:
            from .preparation import install_analytical

            install_analytical(self)
        else:
            self._remove_hooks()
            self._streaming_reducers = []
            self.stream_module = convert_modules_for_streaming(self.stream_module, self.geometry, self._streaming_reducers)
            self._register_input_saliency_hook()
        try:
            self._bind_lifecycle()
        except BaseException:
            self.disable()
            raise

    def disable(self):
        """Require pending replay to finish before changing registrations."""
        self._forward_state.check_available()
        if self.analytical_plan is not None:
            self.restore_analytical()
            return
        self._remove_hooks()
        self.saliency_input_module = None
        self.stream_module = reset_converted_modules(self.stream_module, self.geometry)
        self._bindings = None
        self._location_layers = ()
        self._replay_layers = ()

    def restore_analytical(self):
        """Return the original model and drop outgoing installation bindings."""
        self._forward_state.check_available()
        self._bindings = None
        self._location_layers = ()
        self._replay_layers = ()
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
        """Return the cache belonging to the preparation route in use.

        Returns
        -------
        dict
            Analytical engines return a copy of the validated plan data.
            Measured engines return their versioned geometry by module name.
        """
        if self.analytical_plan is not None:
            return deepcopy(self.analytical_cache)
        return tile_cache.get_tile_cache(self)

    def load_tile_cache(self, state):
        """Install geometry from a compatible cache and enable streaming layers.

        Parameters
        ----------
        state : dict
            Cache containing the supported engine cache version and measurements.

        Raises
        ------
        ValueError
            If the cache version is incompatible.
        """
        self._forward_state.check_available()
        if self.analytical_plan is not None:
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
            return None
        # The legacy cache delegate calls enable(), which binds the new layers.
        return tile_cache.load_tile_cache(self, state)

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
            self._saved_tensors = {}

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
            self._saved_tensors = {}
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
        """Replay one input tile and accumulate gradients for its output heads.

        Parameters
        ----------
        backward_ctx : ReplayInputs
            Replay context for the current backward tile.
        input_y : int
            Vertical tile origin in input-image pixels.
        input_x : int
            Horizontal tile origin in input-image pixels.
        sides : Sides
            Flags identifying tile edges that touch the image boundary.
        """
        input_loc = Box(input_y, backward_ctx.heads.tile_shape[-2], input_x, backward_ctx.heads.tile_shape[-1], sides)
        tile = backward_ctx.image[
            :,
            :,
            input_y : input_y + backward_ctx.heads.tile_shape[-2],
            input_x : input_x + backward_ctx.heads.tile_shape[-1],
        ]

        self._saved_tensors = {}

        if not self.copy_to_gpu:
            tile = tile.to(self.device, non_blocking=True)

        for layer in self._location_layers:
            layer.input_loc = input_loc

        if self.should_normalize:
            tile = self._normalize_on_gpu(tile)

        capture = getattr(self, "_input_saliency", None)
        with capture_input_gradient(capture, tile, input_loc, self.saliency_input_module) as tile:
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
            replay_heads(tile_output, backward_ctx, input_y, input_x, sides)

    def _plan_image(self, image):
        """Compute the bound head sizes and aligned traversal in input pixels."""
        return planning.bind_image(
            image, self.tile_shape, self._compute_full_output_sizes(image),
            self._compute_valid_input_step(*self._compute_valid_output_sizes()),
            self._compute_internal_alignment(),
        )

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
        outputs, _ = _flatten_output_structure(self.stream_module(tile))
        return outputs

    def _compute_full_output_sizes(self, image):
        """Evaluate live size rules once per call in internal payload order."""
        if self.analytical_plan is None:
            return planning.compute_full_output_sizes(self.geometry, self.tile_shape, image)
        sizes = self.analytical_plan.output_sizes(tuple(image.shape[-2:]))
        heights, widths = zip(*sizes)
        return list(heights), list(widths)

    def _compute_internal_alignment(self):
        """Return the common tile-origin period in input pixels."""
        if self.analytical_plan is None:
            return planning.compute_internal_alignment(
                self.stream_module.modules(), self._module_alignment_stats
            )
        return self.analytical_plan.geometry.required_input_alignment

    def _compute_valid_input_step(self, valid_output_heights, valid_output_widths):
        """Use the step already aligned across all analytical payloads."""
        if self.analytical_plan is None:
            return planning.compute_valid_input_step(
                self.geometry, valid_output_heights, valid_output_widths,
                self._compute_multi_output_input_step,
                self._compute_internal_safe_input_step, self._compute_internal_alignment,
            )
        return self.analytical_plan.geometry.safe_step

    def _compute_internal_safe_input_step(self):
        """Return the backward-safe step in input pixels."""
        return planning.compute_internal_safe_input_step(
            self.tile_shape, self.geometry, self.stream_module.modules()
        )

    def _module_alignment_stats(self, module):
        """Return upstream and local spatial stride vectors."""
        return planning.module_alignment_stats(self.geometry, module)

    def _compute_multi_output_input_step(
        self, valid_output_heights, valid_output_widths, include_grad_safe=True
    ):
        """Return the joint head step in input pixels."""
        return planning.compute_multi_output_input_step(
            self.geometry, valid_output_heights, valid_output_widths,
            self._compute_internal_safe_input_step, self._compute_internal_alignment,
            include_grad_safe,
        )

    def _compute_valid_output_sizes(self):
        """Return valid tile extents in each output head's pixels."""
        return planning.compute_valid_output_sizes(self.geometry)

    def _register_input_saliency_hook(self):
        """Install the observer belonging to the current streaming model."""
        register_input_saliency_hook(self)

    def _backward_saliency_hook(self, module, grad_in, grad_out, is_bias=False, change_grad=True):
        """Preserve direct assembly callers and their positional hook signature."""
        return backward_saliency_hook(self, module, grad_in, grad_out, is_bias, change_grad)

    # Direct construction retains the historical calibration transaction
    # until probe removal. Prepared engines enter through from_analytical.
    def _geometry_probe(self):
        """Share the measurement transaction's temporary tables with its observers."""
        return GeometryProbe(
            stream_module=getattr(self, "stream_module", None),
            geometry=self.geometry, tile_shape=getattr(self, "tile_shape", None),
            dtype=getattr(self, "dtype", None), device=getattr(self, "device", None),
            eps=getattr(self, "eps", 1e-5),
            _saved_tensors=getattr(self, "_saved_tensors", {}), _stats_per_grad_fn=getattr(self, "_stats_per_grad_fn", {}),
            _print_verbose=self._print_verbose, _hooks=getattr(self, "_hooks", []),
        )

    def _forward_gather_statistics_hook(self, module, inpt, output):
        return self._geometry_probe()._forward_gather_statistics_hook(module, inpt, output)

    def _backward_gather_statistics_hook(self, module, grad_in, grad_out):
        return self._geometry_probe()._backward_gather_statistics_hook(module, grad_in, grad_out)

    def _print_verbose(self, *args: object, **kwargs: object) -> None:
        """Print the supplied arguments only when verbose setup reporting is enabled.
        """
        if self.verbose:
            print(*args, **kwargs)

    def _configure(self):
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
        state_dict = self._geometry_probe()._save_parameters()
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
        self._geometry_probe()._set_streaming_merge_statistics_mode(False)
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
        self._geometry_probe()._restore_parameters(state_dict)
        for parameter, gradient, value in original_gradients:
            parameter.grad = gradient
            if gradient is not None:
                with torch.no_grad():
                    gradient.copy_(value)

    def _measure_geometry(self):
        """Measure forward and backward tile geometry using temporary model state."""
        self._reset_parameters_to_constant()
        self._geometry_probe()._set_reducer_passthrough(True)
        self._set_channel_layer_norm_statistics_passthrough(True)
        self._stats_per_grad_fn = {}
        if self.statistics_on_cpu:
            self.stream_module = self.stream_module.cpu()
            self.device = torch.device("cpu")
        tile = torch.ones(self.tile_shape, dtype=self.dtype, requires_grad=True, device=self.device)
        probe = self._geometry_probe()
        probe._add_hooks_for_statistics()
        probe._set_streaming_merge_statistics_mode(True)
        try:
            probe._gather_forward_statistics(tile)
            self._print_verbose("")
            probe._gather_backward_statistics(tile)
        finally:
            probe._set_streaming_merge_statistics_mode(False)

    def _restore_measured_model(self, state_dict, original_modules, original_device):
        """Remove measurement state before inspecting the public output."""
        if self.statistics_on_cpu:
            self.stream_module = self.stream_module.to(original_device)
            self.device = original_device
        self._remove_hooks()
        self._geometry_probe()._set_reducer_passthrough(False)
        self._set_channel_layer_norm_statistics_passthrough(False)
        self._geometry_probe()._restore_parameters(state_dict)
        for module, _, training in original_modules:
            module.training = training

    def _capture_public_output_spec(self) -> None:
        """Capture user-facing output structure with reducers in normal (non-passthrough) mode."""
        spec_tile = torch.ones(self.tile_shape, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            output = self.stream_module(spec_tile)
        _, output_spec = _flatten_output_structure(output)
        self.geometry.output_spec = output_spec

    def _set_channel_layer_norm_statistics_passthrough(self, enabled: bool):
        return self._geometry_probe()._set_channel_layer_norm_statistics_passthrough(enabled)

    def _reset_parameters_to_constant(self):
        return self._geometry_probe()._reset_parameters_to_constant()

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

    def _remove_hooks(self):
        """Remove every engine-owned hook and clear its handle list.
        """
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
