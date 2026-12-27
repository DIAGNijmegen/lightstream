"""Compatibility constructor for analytical streaming preparation."""

from copy import deepcopy
from typing import Any, Callable, Optional

from torch import nn


class StreamingConstructor:
    def __init__(
        self,
        model: nn.Module,
        tile_size: int,
        verbose: bool = True,
        deterministic: bool = False,
        saliency: bool = False,
        diagnose_saliency_assembly: bool = False,
        copy_to_gpu: bool = False,
        statistics_on_cpu: bool = True,
        normalize_on_gpu: bool = True,
        mean: Optional[tuple[float, float, float]] = None,
        std: Optional[tuple[float, float, float]] = None,
        tile_cache: Optional[dict] = None,
        add_keep_modules: Optional[list[type[nn.Module]]] = None,
        before_streaming_init_callbacks: Optional[list[Callable[..., Any]]] = None,
        after_streaming_init_callbacks: Optional[list[Callable[..., Any]]] = None,
        cache_only: bool = False,
        *, registry=None,
    ):
        """Store the model and options for analytical preparation.

        Parameters
        ----------
        model : nn.Module
            Native RGB model on its execution device. Installation can replace
            child modules in place. Use the root returned by preparation.
        tile_size : int
            Side length of a square input tile in pixels.
        verbose : bool, optional
            Enable setup messages. Tile diagnostics use the engine's debug log.
        deterministic : bool, optional
            Compatibility flag. Analytical preparation leaves global cuDNN settings unchanged.
        saliency : bool, optional
            Accumulate gradients of model inputs during replay.
        diagnose_saliency_assembly : bool, optional
            Retain additional full-resolution maps when saliency is enabled.
        copy_to_gpu : bool, optional
            Transfer the image as a whole instead of moving individual tiles.
        statistics_on_cpu : bool, optional
            Placement check. False requires CUDA parameters or buffers.
            Analytical preparation traces symbolically and preserves placement.
        normalize_on_gpu : bool, optional
            Divide tiles by 255, then subtract the channel means and divide by
            the standard deviations. Disable for inputs already in model units.
        mean, std : tuple of float, optional
            Per-channel values in RGB order. The default ImageNet constants
            are for raw three-channel images. Disable normalization when
            the caller already supplies model-ready values.
        tile_cache : dict, optional
            Analytical plan from a compatible engine. Preparation validates
            the current FX graph even on a hit.
        add_keep_modules : list of module types, optional
            Treat these registered operators as leaves during tracing.
        before_streaming_init_callbacks, after_streaming_init_callbacks : list of callable, optional
            Run on a cache miss. The first list sees the native model before
            analysis. The second runs after entry state is restored and
            before installation. Geometry-changing callbacks fail validation.
        cache_only : bool, optional
            Require a compatible supplied plan without regeneration.
        registry : OperatorRegistry, optional
            Geometry providers and installation rules for this model.
        """
        self.model = model

        self.tile_size = tile_size
        self.verbose = verbose
        self.deterministic = deterministic
        self.saliency = saliency
        self.diagnose_saliency_assembly = diagnose_saliency_assembly
        self.copy_to_gpu = copy_to_gpu
        self.statistics_on_cpu = statistics_on_cpu
        self.normalize_on_gpu = normalize_on_gpu
        self.mean = mean
        self.std = std
        self.tile_cache = tile_cache
        self.cache_only = cache_only
        self.registry = registry
        self._extra_leaves = []

        self.before_streaming_init_callbacks = before_streaming_init_callbacks or []
        self.after_streaming_init_callbacks = after_streaming_init_callbacks or []

        if add_keep_modules is not None:
            self.add_modules_to_keep(add_keep_modules)

    def add_modules_to_keep(self, module_list: list) -> None:
        """Treat registered module types as leaves for this constructor."""
        self._extra_leaves.extend(module_list)

    def prepare_streaming_model(self) -> nn.Module:
        """Prepare streaming and restore the caller's model if setup fails.

        Returns
        -------
        StreamingEngine
            Prepared module with analytical geometry and live layer bindings.

        Raises
        ------
        ValueError
            If the tile or configuration is invalid, or strict reuse fails.
        """
        from lightstream._streaming_setup import prepare

        options = {name: getattr(self, name) for name in (
            "verbose", "deterministic", "saliency", "diagnose_saliency_assembly",
            "copy_to_gpu", "statistics_on_cpu", "normalize_on_gpu", "mean", "std",
            "before_streaming_init_callbacks", "after_streaming_init_callbacks", "cache_only",
        )}
        if self._extra_leaves:
            options["add_keep_modules"] = self._extra_leaves
        return prepare(self.model, self.tile_size, None, self.tile_cache, options,
                       registry=self.registry)

    def create_streaming_model(self) -> nn.Module:
        """Prepare through the analytical route."""
        return self.prepare_streaming_model()

    def save_parameters(self) -> dict:
        """Return a detached snapshot of current model weights."""
        return deepcopy(self.model.state_dict())
