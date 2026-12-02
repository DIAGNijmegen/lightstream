import math
import torch
import torch.nn.functional as F
from torch import nn
from .base import AdditiveReducer, spatial_sum, normalize_attention_logits, softmax_statistics

from .attention import SoftmaxAttentionReducer

class AttentionGeMReducer(SoftmaxAttentionReducer):
    def __init__(self, r_init=4.0, eps=1e-6, accumulator_dtype=None, uniform_attention_eps=0.0,
                 mask_resize=False, mask_resize_mode="nearest", stopgrad_attention=False):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode, stopgrad_attention)
        if not math.isfinite(uniform_attention_eps) or not 0 <= uniform_attention_eps <= 1:
            raise ValueError("uniform_attention_eps must be between zero and one")
        self.eps, self.uniform_attention_eps = float(eps), float(uniform_attention_eps)
        self.register_buffer("r", torch.tensor(float(r_init)))

    @property
    def current_r(self):
        return self.r

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        values, valid = self._values(inputs, valid_mask, 2)
        logits = normalize_attention_logits(inputs[1], values).to(values.dtype)
        if self.stopgrad_attention:
            logits = logits.detach()
        powered = values.clamp_min(self.eps).pow(self.r.to(values.dtype))
        maximum, denominator, numerator = softmax_statistics(logits, powered, valid)
        return maximum, denominator, numerator, spatial_sum(torch.where(valid, powered, 0)), spatial_sum(valid.to(values.dtype))

    def _merge_statistics(self, a, b):
        return (*super()._merge_statistics(a[:3], b[:3]), a[3] + b[3], a[4] + b[4])

    def _replay_statistics(self, tile, global_statistics):
        return (*super()._replay_statistics(tile[:3], global_statistics[:3]), tile[3], tile[4])

    def compute_image_result(self, *statistics):
        maximum, denominator, numerator, uniform_sum, count = statistics
        attention = super().compute_image_result(maximum, denominator, numerator)
        uniform = uniform_sum / count.clamp_min(1)
        mixed = (1 - self.uniform_attention_eps) * attention + self.uniform_attention_eps * uniform
        return mixed.clamp_min(self.eps).pow(1 / self.r.to(mixed.dtype))


class FusedAttentionGeMReducer(AttentionGeMReducer):
    def __init__(self, r_init=4.0, eps=1e-6, value_weights=(0.3, 0.4, 0.3),
                 attention_weights=(0.3, 0.4, 0.3), accumulator_dtype=None,
                 uniform_attention_eps=0.0, mask_resize=False, mask_resize_mode="nearest"):
        super().__init__(r_init, eps, accumulator_dtype, uniform_attention_eps, mask_resize, mask_resize_mode)
        if len(value_weights) != 3 or len(attention_weights) != 3:
            raise ValueError("Exactly three value and attention weights are required")
        self.register_buffer("value_weights", torch.tensor(value_weights, dtype=torch.float32))
        self.register_buffer("attention_weights", torch.tensor(attention_weights, dtype=torch.float32))
        if not torch.isfinite(self.value_weights).all() or not torch.isfinite(self.attention_weights).all():
            raise ValueError("Weights must be finite")

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        reference, valid = self._values(inputs, valid_mask, 6)
        if inputs[1].shape != reference.shape or inputs[2].shape != reference.shape:
            raise ValueError("Value maps must have identical shapes")
        weights = self.value_weights.to(reference.dtype)
        values = sum(weights[i] * inputs[i].to(reference.dtype) for i in range(3))
        powered = values.clamp_min(self.eps).pow(self.r.to(reference.dtype))
        branches = tuple(softmax_statistics(normalize_attention_logits(inputs[i+3], reference).to(reference.dtype), powered, valid) for i in range(3))
        return (*branches[0], *branches[1], *branches[2], spatial_sum(torch.where(valid, powered, 0)), spatial_sum(valid.to(reference.dtype)))

    def _merge_statistics(self, a, b):
        branches = [SoftmaxAttentionReducer._merge_statistics(self, a[i:i+3], b[i:i+3]) for i in (0, 3, 6)]
        return (*branches[0], *branches[1], *branches[2], a[9]+b[9], a[10]+b[10])

    def _replay_statistics(self, tile, global_statistics):
        branches = [SoftmaxAttentionReducer._replay_statistics(self, tile[i:i+3], global_statistics[i:i+3]) for i in (0, 3, 6)]
        return (*branches[0], *branches[1], *branches[2], tile[9], tile[10])

    def compute_image_result(self, *statistics):
        branches = [SoftmaxAttentionReducer.compute_image_result(self, *statistics[i:i+3]) for i in (0, 3, 6)]
        weights = self.attention_weights.to(branches[0].dtype)
        attention = sum(weights[i] * branches[i] for i in range(3))
        uniform = statistics[9] / statistics[10].clamp_min(1)
        mixed = (1-self.uniform_attention_eps)*attention + self.uniform_attention_eps*uniform
        return mixed.clamp_min(self.eps).pow(1/self.r.to(mixed.dtype))
