"""Composable reducers for whole-image and tiled execution."""
from .base import AdditiveReducer
from .basic import SumReducer, MeanReducer, GeMReducer, NGWPReducer, SizeFocalReducer
from .attention import (NormalizedSigmoidAttentionReducer, SoftmaxAttentionReducer,
                        LogitAttentionPoolingReducer, SigmoidAttentionPoolingReducer)
from .mse import MSEReducer
from .attention_gem import AttentionGeMReducer, FusedAttentionGeMReducer
from .kl import AttentionKLDivergenceReducer

__all__ = [name for name in globals() if name.endswith("Reducer")]
