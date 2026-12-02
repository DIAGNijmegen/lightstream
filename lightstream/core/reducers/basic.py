import math
import torch
import torch.nn.functional as F
from torch import nn
from .base import AdditiveReducer, spatial_sum, normalize_attention_logits, softmax_statistics

class SumReducer(AdditiveReducer):
    def compute_tile_statistics(self, *inputs, valid_mask=None):
        x, valid = self._values(inputs, valid_mask, 1)
        return (spatial_sum(torch.where(valid, x, 0)),)

    def compute_image_result(self, *statistics):
        return statistics[0]


class MeanReducer(AdditiveReducer):
    def compute_tile_statistics(self, *inputs, valid_mask=None):
        x, valid = self._values(inputs, valid_mask, 1)
        return spatial_sum(torch.where(valid, x, 0)), spatial_sum(valid.to(x.dtype))

    def compute_image_result(self, *statistics):
        total, count = statistics
        return total / count.clamp_min(1)


class GeMReducer(MeanReducer):
    def __init__(self, r_init=4.0, eps=1e-6, accumulator_dtype=None, learnable_r=False,
                 mask_resize=False, mask_resize_mode="nearest", r=None, r_parameter=None):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode)
        self.eps = float(eps)
        self.learnable_r = bool(learnable_r or r_parameter is not None)
        value = torch.tensor(float(r_init if r is None else r))
        if r_parameter is not None:
            self.r = r_parameter
        elif learnable_r:
            self.r = nn.Parameter(value)
        else:
            self.register_buffer("r", value)

    @property
    def current_r(self):
        return self.r

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        x, valid = self._values(inputs, valid_mask, 1)
        powered = x.clamp_min(self.eps).pow(self.r.to(x.dtype))
        return spatial_sum(torch.where(valid, powered, 0)), spatial_sum(valid.to(x.dtype))

    def compute_image_result(self, *statistics):
        total, count = statistics
        return (total / count.clamp_min(1)).clamp_min(self.eps).pow(1 / self.r.to(total.dtype))


class NGWPReducer(AdditiveReducer):
    def __init__(self, eps=1.0, accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest"):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode)
        if not math.isfinite(eps) or eps < 0:
            raise ValueError("eps must be finite and non-negative")
        self.eps = float(eps)

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        x, valid = self._values(inputs, valid_mask, 2)
        if inputs[1].shape != x.shape:
            raise ValueError("NGWP inputs must have identical shapes")
        weights = torch.where(valid, inputs[1].to(x.dtype), 0)
        return spatial_sum(x * weights), spatial_sum(weights)

    def compute_image_result(self, *statistics):
        numerator, denominator = statistics
        return numerator / (denominator + self.eps)


class SizeFocalReducer(MeanReducer):
    def __init__(self, p=3.0, lambda_=0.01, accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest"):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode)
        if not math.isfinite(p) or not math.isfinite(lambda_) or lambda_ <= 0:
            raise ValueError("p must be finite and lambda_ must be positive and finite")
        self.p, self.lambda_ = float(p), float(lambda_)

    def compute_image_result(self, *statistics):
        total, count = statistics
        mean = total / count.clamp_min(1)
        result = (1 - mean).pow(self.p) * (mean + self.lambda_).log()
        return torch.where(count > 0, result, torch.zeros_like(result))


