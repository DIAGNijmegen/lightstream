"""
This file contains the StreamingConstructor class that converts existing CNN networks into networks capable
of streaming large inputs. During the creation of streaming layers in scnn.py, lost statistics are calculated so that
only the correct parts of the input are considered when calculating gradients. Such an approach is necessary due to
many networks having padding, which will create wrong results when tiles are streamed which should not be padded.

However, only convolutional and local pooling layers need to be used for calculating streaming statistics
since they will have padding. Most other modules (normalization layers, fully connected layers) are not compatible
with streaming or will be kept on module.eval() during both training and inference. Channel-only normalization
through ChannelLayerNorm and layer scaling through LayerScale are the supported exceptions because they do not
mix spatial positions.

"""

import torch
import torch.nn as nn

from copy import deepcopy
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.engine import tile_cache as engine_tile_cache
from lightstream.core.reducers import AdditiveReducer
from lightstream.core.layers.layer_norm import ChannelLayerNorm
from lightstream.core.layers.layer_scale import LayerScale
from lightstream.core.layers.statisticsprobe import StatisticsProbe
from lightstream.core.layers.merge import StreamingMerge
from typing import Any, Callable, Optional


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
        add_keep_modules: Optional[list[nn.Module]] = None,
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
            Analytical setup stores this flag without changing cuDNN settings.
            Only the legacy measured route requests deterministic cuDNN setup.
        saliency : bool, optional
            Accumulate gradients of model inputs during replay.
        diagnose_saliency_assembly : bool, optional
            Retain additional full-resolution maps when saliency is enabled.
        copy_to_gpu : bool, optional
            Transfer the image as a whole instead of moving individual tiles.
        statistics_on_cpu : bool, optional
            Legacy placement option. False requires CUDA parameters or buffers.
            Analytical preparation traces symbolically and preserves placement.
        normalize_on_gpu : bool, optional
            Divide tiles by 255, then subtract the channel means and divide by
            the standard deviations. Disable for inputs already in model units.
        mean, std : tuple of float, optional
            Per-channel normalization values in RGB order. ImageNet defaults
            apply when omitted.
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
        self._analytical_add_keep_modules = []

        self.before_streaming_init_callbacks = before_streaming_init_callbacks or []
        self.after_streaming_init_callbacks = after_streaming_init_callbacks or []

        self.keep_modules = [
            torch.nn.Conv1d,
            torch.nn.Conv2d,
            torch.nn.Conv3d,
            torch.nn.AvgPool1d,
            torch.nn.AvgPool2d,
            torch.nn.AvgPool3d,
            torch.nn.MaxPool1d,
            torch.nn.MaxPool2d,
            torch.nn.MaxPool3d,
            torch.nn.Upsample,
            ChannelLayerNorm,
            LayerScale,
            StatisticsProbe,
            StreamingMerge,
            AdditiveReducer,
        ]

        if add_keep_modules is not None:
            self.add_modules_to_keep(add_keep_modules)


    def _print_verbose(self, *args: object, **kwargs: object) -> None:
        if self.verbose:
            print(*args, **kwargs)

    def add_modules_to_keep(self, module_list: list) -> None:
        """Add extra layers to keep during streaming tile calculations

        Modules in the keep_modules list will not be set to nn.Identity() during streaming initialization
        Parameters
        ----------
        module_list : list
            A list of torch modules to add to the keep_modules list.
        """

        self.keep_modules.extend(module_list)
        self._analytical_add_keep_modules.extend(module_list)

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
        if self._analytical_add_keep_modules:
            options["add_keep_modules"] = self._analytical_add_keep_modules
        return prepare(self.model, self.tile_size, None, self.tile_cache, options,
                       registry=self.registry)

    def _prepare_analytical(self, *, cache_path=None):
        """Use the inactive analytical delegate with constructor options."""
        from lightstream._streaming_setup import _prepare_analytical

        options = {name: getattr(self, name) for name in (
            "verbose", "deterministic", "saliency", "diagnose_saliency_assembly",
            "copy_to_gpu", "statistics_on_cpu", "normalize_on_gpu", "mean", "std",
            "before_streaming_init_callbacks", "after_streaming_init_callbacks",
        )}
        if self._analytical_add_keep_modules:
            options["add_keep_modules"] = self._analytical_add_keep_modules
        return _prepare_analytical(self.model, self.tile_size, cache_path,
                                   self.tile_cache, registry=self.registry,
                                   cache_only=self.cache_only, constructor_options=options)

    def _prepare_streaming_model(self, original_state: dict) -> nn.Module:
        """Run tile setup; compatible caches skip callbacks, while fresh setups run
        before callbacks before engine construction and after callbacks only after
        original layers and preparation-entry weights have been restored.
        Returns
        -------
        sCNN : torch.nn.modules
            The streaming module
        """

        # If tile cache is available, it has already been initialized successfully once
        if self.cache_only and not engine_tile_cache.is_valid(self.tile_cache, self.model):
            raise ValueError("Invalid tile cache; cache-only preparation cannot measure geometry")
        if engine_tile_cache.is_compatible(self.tile_cache):
            return self.create_streaming_model()

        # Kept only for this setup call: legacy restoration needs the original leaf layers.
        model_copy = deepcopy(self.model)

        self._print_verbose("")
        # Prepare for streaming tile statistics calculations
        self._print_verbose("Converting modules to nn.Identity()")
        self.convert_to_identity(self.model)
        # execute any callbacks that further preprocess the model
        self._print_verbose("Executing pre-streaming initialization callbacks (if any):")
        self._execute_before_callbacks()

        self._print_verbose("Initializing streaming model")
        sCNN = self.create_streaming_model()

        # check self.stream_network, and reload the proper weights
        self._print_verbose("Restoring model weights")
        self.restore_model_layers(model_copy, sCNN.stream_module)
        sCNN.stream_module.load_state_dict(original_state)

        self._print_verbose("Executing post-streaming initialization callbacks (if any):")
        self._execute_after_callbacks()
        return sCNN

    def _execute_before_callbacks(self) -> None:
        for cb_func in self.before_streaming_init_callbacks:
            self._print_verbose(f"Executing callback function {cb_func}")
            cb_func(self.model)
        self._print_verbose("")

    def _execute_after_callbacks(self):
        for cb_func in self.after_streaming_init_callbacks:
            self._print_verbose(f"Executing callback function {cb_func}")
            cb_func(self.model)
        self._print_verbose("")

    def create_streaming_model(self) -> nn.Module:
        """Prepare through the analytical route."""
        return self.prepare_streaming_model()

    def save_parameters(self) -> dict:
        """Return a detached snapshot of current model weights."""
        return deepcopy(self.model.state_dict())

    def convert_to_identity(self, model: torch.nn.modules) -> None:
        """Convert non-conv and non-local pooling layers to identity

        Parameters
        ----------
        model : torch.nn.Sequential
            The model to substitute
        """

        for n, module in model.named_children():
            if isinstance(module, tuple(self.keep_modules)):
                continue

            if len(list(module.children())) > 0:
                # compound module, go inside it
                self.convert_to_identity(module)
                continue

            # if new module is assigned to a variable, e.g. new = nn.Identity(), then it's considered a duplicate in
            # module.named_children used later. Instead, we use in-place assignment, so each new module is unique
            try:
                n = int(n)
                model[n] = torch.nn.Identity()
            except ValueError:
                setattr(model, str(n), torch.nn.Identity())

    def restore_model_layers(self, model_ref: nn.Module, model_rep: nn.Module) -> None:
        """Restore model layers from Identity to what they were before

        This function requires an exact copy of the model (model_ref) before its layers were set to nn.Identity()
        (model_rep)

        Parameters
        ----------
        model_ref : torch.nn.modules
            The copy of the model before it was set to nn.Identity()
        model_rep : torch.nn.modules
            The stream_module attribute within the streaming model that were set to nn.Identity
        """

        for ref, rep in zip(model_ref.named_children(), model_rep.named_children()):
            n_ref, module_ref = ref
            n_rep, module_rep = rep

            if len(list(module_ref.children())) > 0:
                # compound module, go inside it
                self.restore_model_layers(module_ref, module_rep)
                continue

            if isinstance(module_rep, torch.nn.Identity):
                # simple module
                try:
                    n_ref = int(n_ref)
                    model_rep[n_rep] = model_ref[n_ref]
                except (ValueError, TypeError):
                    try:
                        setattr(model_rep, n_rep, model_ref[int(n_ref)])
                    except (ValueError, TypeError):
                        # Try setting it through block dot operations
                        setattr(model_rep, n_rep, getattr(model_ref, n_ref))
