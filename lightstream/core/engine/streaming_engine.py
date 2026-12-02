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
    """Configure and run a module using tiled forward and backward passes."""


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
    ):
        """
        Parameters:
            stream_module (torch.nn.Module): modules containing the to be streamed layers
            tile_shape (tuple, NCHW): size of the to be streamed tiles
            verbose (bool): if True, print setup-time tile statistics and progress output
                during configuration. Per-forward tiling diagnostics are emitted through this
                module's logger at DEBUG level (default is False).
            deterministic (bool): whether to use the deterministic algorithms for cudnn
            saliency (bool): will gather the gradients of the input image (saliency map)
            diagnose_saliency_assembly (bool): additionally retain per-tile saliency
                transformation metadata and counterfactual candidate maps when saliency is enabled.
            eps (float): epsilon error to compare floating values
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
        if tile_cache.is_compatible(state_dict):
            self.load_tile_cache(state_dict)
        else:
            self._configure()

    def get_tile_cache(self):
        return tile_cache.get_tile_cache(self)

    def load_tile_cache(self, state):
        return tile_cache.load_tile_cache(self, state)

    def forward(self, image, result_on_cpu=False, mask=None, validate_input_alignment=False):
        """Stream an image through the model, returning its structured outputs."""
        return tiled_forward(self, image, result_on_cpu=result_on_cpu, mask=mask,
                                         validate_input_alignment=validate_input_alignment)

    def backward(self, image, grad, mask=None):
        """Replay the forward tiles to accumulate model and optional input gradients."""
        return tiled_backward(self, image, grad, mask=mask)
