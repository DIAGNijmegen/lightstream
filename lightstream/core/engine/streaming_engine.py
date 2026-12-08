"""Public entry point for configuring and executing a tiled model.
"""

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
    """Run a measured model over an NCHW image in spatial tiles.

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
        super().__init__()
        self.stream_module = stream_module
        self.verbose = verbose
        self.deterministic = deterministic
        self.eps = eps
        self.device = next(stream_module.parameters()).device
        self.dtype = next(stream_module.parameters()).dtype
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

        self.geometry = ModelTileGeometry()
        self._saved_tensors = {}
        self.debug_reducer_replay = False
        self.debug_forward_sentinel_check = False
        self.debug_backward_tile_alignment = False
        self._hooks = []
        self._forward_state = TiledForwardState()
        self._streaming_reducers = []
        self._forward_state.reducer_head_map = {}
        self._forward_state.reducer_input_indices = {}
        if cache_only and not tile_cache.is_valid(state_dict, stream_module):
            raise ValueError("Invalid tile cache; cache-only engine cannot measure geometry")
        if tile_cache.is_compatible(state_dict):
            self.load_tile_cache(state_dict)
        else:
            self._configure()

    def get_tile_cache(self):
        """Build a versioned cache of geometry keyed by module name.

        Returns
        -------
        dict
            Measured layer and head geometry used by compatible engine
            instances to initialize without rerunning the setup probe.
        """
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
        return tile_cache.load_tile_cache(self, state)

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
