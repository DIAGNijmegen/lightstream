import math
import torch
import torch.nn.functional as F
from torch import nn
from .base import AdditiveReducer, spatial_sum, normalize_attention_logits, softmax_statistics

class MSEReducer(AdditiveReducer):
    """Spatial population variance using centered, mergeable moments."""
    def __init__(self, use_softmax=False, accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest"):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode)
        self.use_softmax = bool(use_softmax)

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        if inputs and not torch.is_floating_point(inputs[0]):
            raise TypeError("MSEReducer requires floating-point values")
        values, valid = self._values(inputs, valid_mask, 1)
        count = spatial_sum(valid.to(values.dtype))
        if self.use_softmax:
            maximum, denominator, _ = softmax_statistics(values, values, valid)
            shifted = torch.where(valid, values - maximum, torch.zeros_like(values))
            weights = torch.where(valid, shifted.exp(), 0)
            return maximum, denominator, spatial_sum(weights.square()), count
        mean = spatial_sum(torch.where(valid, values, 0)) / count.clamp_min(1)
        centered = torch.where(valid, values - mean, 0)
        return count, mean, spatial_sum(centered.square())

    def _merge_statistics(self, a, b):
        if self.use_softmax:
            maximum = torch.maximum(a[0], b[0])
            left, right = (a[0] - maximum).exp(), (b[0] - maximum).exp()
            return maximum, a[1]*left + b[1]*right, a[2]*left.square() + b[2]*right.square(), a[3] + b[3]
        count = a[0] + b[0]
        delta = b[1] - a[1]
        mean = a[1] + delta * b[0] / count.clamp_min(1)
        moment = a[2] + b[2] + delta.square() * a[0] * b[0] / count.clamp_min(1)
        return count, mean, moment

    def _replay_statistics(self, tile, global_statistics):
        if self.use_softmax:
            scale = (tile[0] - global_statistics[0]).exp()
            return global_statistics[0], tile[1]*scale, tile[2]*scale.square(), tile[3]
        count, mean, moment = tile
        return count, global_statistics[1], moment + count * (mean - global_statistics[1]).square()

    def compute_image_result(self, *statistics):
        if not self.use_softmax:
            count, _, moment = statistics
            return moment / count.clamp_min(1)
        _, denominator, square, count = statistics
        safe = count.clamp_min(1)
        safe_denominator = torch.where(count > 0, denominator, torch.ones_like(denominator))
        result = square / safe_denominator.square() / safe - safe.reciprocal().square()
        return torch.where(count > 0, result.clamp_min(0), torch.zeros_like(result))


