from lightstream.core.engine.model_tile_geometry import ModelTileGeometry
from lightstream.core.engine.state import ForwardState
from lightstream.core.constructor import StreamingConstructor
import torch.nn as nn
from lightstream.core.scnn.scnn import StreamingCNN
from lightstream.core.reducers import SumReducer, MeanReducer

def _metadata_only_scnn(module):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = ForwardState()
    nn.Module.__init__(scnn)
    scnn.analytical_plan = None
    scnn.stream_module = module
    scnn.geometry.module_stats = {}
    return scnn

class AllReducerHeadsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
        )
        self.sum_head = nn.Sequential(nn.Conv2d(6, 2, kernel_size=1, bias=False), SumReducer())
        self.mean_head = nn.Sequential(nn.Conv2d(6, 3, kernel_size=1, bias=False), MeanReducer())

    def forward(self, x):
        feat = self.backbone(x)
        return self.sum_head(feat), self.mean_head(feat)

def _make_streaming(model: nn.Module, tile_size: int = 4):
    constructor = StreamingConstructor(
        model,
        tile_size=tile_size,
        verbose=False,
        deterministic=True,
        copy_to_gpu=False,
        statistics_on_cpu=True,
        normalize_on_gpu=False,
    )
    return constructor.prepare_streaming_model()

