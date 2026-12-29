"""Importable fixture builders shared by legacy data and CUDA checks."""

from copy import deepcopy

import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.defaults import production_registry
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.engine.planning import ModelTileGeometry
from lightstream.core.engine.state import ForwardState
from lightstream.core.engine.streaming_engine import StreamingEngine as StreamingCNN
from lightstream.core.reducers import SumReducer, MeanReducer


class _FixtureSoftplus(nn.Softplus):
    """Retain the native operation with a data-only identity for its scalar settings."""

    def cache_fingerprint(self):
        return {"version": 1, "beta": self.beta, "threshold": self.threshold}


def _softplus_registry():
    """Limit this extra pointwise leaf to models that opt into the fixture."""
    registry = production_registry()
    registry.register_module(_FixtureSoftplus, geometry=PointwiseGeometry(), leaf=True)
    return registry


def _metadata_only_scnn(module):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._forward_state = ForwardState()
    nn.Module.__init__(scnn)
    scnn.stream_module = module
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


def _make_streaming(model: nn.Module, tile_size: int = 4, *, registry=None):
    """Prepare a separate CUDA copy so subsequent native calls remain untiled."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for reducer integration")
    if any(not tensor.is_cuda for tensor in (*model.parameters(), *model.buffers())):
        raise ValueError("Move the model and all buffers to CUDA before preparation")
    return prepare_streaming(
        deepcopy(model), tile_size=tile_size, registry=registry, saliency=True,
        verbose=False, deterministic=True, copy_to_gpu=False,
        statistics_on_cpu=False, normalize_on_gpu=False,
    )
