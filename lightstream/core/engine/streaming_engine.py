"""Public entry point for configuring and executing a tiled model.
"""

from copy import deepcopy

import torch

from .model_configuration import ModelConfigurationMixin
from .tile_geometry_measurement import TileGeometryMeasurementMixin
from .model_outputs import ModelOutputsMixin
from .tiled_forward import TiledForwardMixin, tiled_forward
from .tiled_backward import TiledBackwardMixin, tiled_backward
from .input_saliency import InputSaliencyMixin
from . import tile_cache
from .tiled_forward_state import TiledForwardState
from .model_tile_geometry import ModelTileGeometry


class StreamingEngine(ModelConfigurationMixin, TileGeometryMeasurementMixin, ModelOutputsMixin, TiledForwardMixin, TiledBackwardMixin, InputSaliencyMixin, torch.nn.Module):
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
        from .analytical_setup import configure_analytical

        # Both routes call nn.Module.__init__ in _initialize_runtime. The
        # measured constructor also owns cache loading and probe selection.
        engine = cls.__new__(cls)
        engine._initialize_runtime(model, (1, 3, tile_size, tile_size), **engine_options)
        object.__setattr__(engine, "_analytical_reference", model)
        configure_analytical(engine, trace, bound, cache)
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
        self._forward_state = TiledForwardState()
        self._streaming_reducers = []
        self._forward_state.reducer_head_map = {}
        self._forward_state.reducer_input_indices = {}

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
        return tile_cache.load_tile_cache(self, state)

    def _compute_full_output_sizes(self, image):
        """Evaluate live size rules once per call in internal payload order."""
        if self.analytical_plan is None:
            return super()._compute_full_output_sizes(image)
        sizes = self.analytical_plan.output_sizes(tuple(image.shape[-2:]))
        heights, widths = zip(*sizes)
        return list(heights), list(widths)

    def _compute_internal_alignment(self):
        """Return the common tile-origin period in input pixels."""
        if self.analytical_plan is None:
            return super()._compute_internal_alignment()
        return self.analytical_plan.geometry.required_input_alignment

    def _compute_valid_input_step(self, valid_output_heights, valid_output_widths):
        """Use the step already aligned across all analytical payloads."""
        if self.analytical_plan is None:
            return super()._compute_valid_input_step(valid_output_heights, valid_output_widths)
        return self.analytical_plan.geometry.safe_step

    def _resolve_reducer_head_map(self, flat_outputs):
        """Bind ordered payload slots on each new traversal, including duplicates."""
        if self.analytical_plan is None:
            return super()._resolve_reducer_head_map(flat_outputs)
        state = self._forward_state
        if state.reducer_head_map or not self._streaming_reducers:
            return
        groups = self.analytical_trace.head_groups
        for group, (_, adapter, _, _) in zip(groups, self.analytical_outputs):
            if adapter is not None:
                state.reducer_head_map[group[0]] = adapter
                state.reducer_input_indices[group[0]] = group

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
        Inference mode releases the retained spatial tensors after stitching.
        """
        return tiled_forward(self, image, result_on_cpu=result_on_cpu, mask=mask,
                                         validate_input_alignment=validate_input_alignment)

    def backward(self, image, grad, mask=None):
        """Replay the matching forward tiles and accumulate gradients in place.

        Parameters
        ----------
        image : torch.Tensor
            NCHW input used for the corresponding forward call.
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
        reducer state.
        """
        return tiled_backward(self, image, grad, mask=mask)
