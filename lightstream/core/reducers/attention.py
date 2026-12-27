import math
import torch
import torch.nn.functional as F
from torch import nn
from .base import AdditiveReducer, spatial_sum, normalize_attention_logits, softmax_statistics

class NormalizedSigmoidAttentionReducer(AdditiveReducer):
    """Weight NCHW values by a shared spatial field of sigmoid scores.

    Notes
    -----
    Pass values followed by attention logits. Normalize the sigmoid weights
    across valid positions separately for each sample. Return zero when
    the sum of weights is zero."""

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        values, valid = self._values(inputs, valid_mask, 2)
        logits = normalize_attention_logits(inputs[1], values).to(values.dtype)
        weights = torch.where(valid, logits.sigmoid(), 0)
        return spatial_sum(weights * values), spatial_sum(weights)

    def compute_image_result(self, *statistics):
        numerator, denominator = statistics
        return torch.where(denominator > 0, numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny),
                           torch.zeros_like(numerator))


class SoftmaxAttentionReducer(AdditiveReducer):
    """Pool NCHW values by the spatial softmax of a separate logit map.

    Parameters
    ----------
    accumulator_dtype : torch.dtype, optional
        Precision for image statistics, either float32 or float64.
    mask_resize : bool, optional
        Permit resizing of the optional selection mask.
    mask_resize_mode : str, optional
        Only nearest-neighbor resizing is supported.
    stopgrad_attention : bool, optional
        Detach attention logits while preserving the gradient through values.

    Notes
    -----
    Pass values first and attention logits second. Multiple logit channels
    are averaged before spatial normalization. The output has shape
    (N, C, 1, 1), with zero for empty selections."""

    def __init__(self, accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest", stopgrad_attention=False):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode)
        self.stopgrad_attention = bool(stopgrad_attention)

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        values, valid = self._values(inputs, valid_mask, 2)
        logits = normalize_attention_logits(inputs[1], values).to(values.dtype)
        if self.stopgrad_attention:
            logits = logits.detach()
        return softmax_statistics(logits, values, valid)

    def _merge_statistics(self, a, b):
        maximum = torch.maximum(a[0], b[0])
        left, right = (a[0] - maximum).exp(), (b[0] - maximum).exp()
        return maximum, a[1] * left + b[1] * right, a[2] * left + b[2] * right

    def _replay_statistics(self, tile, global_statistics):
        scale = (tile[0] - global_statistics[0]).exp()
        return global_statistics[0], tile[1] * scale, tile[2] * scale

    def compute_image_result(self, *statistics):
        _, denominator, numerator = statistics
        return torch.where(denominator > 0, numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny),
                           torch.zeros_like(numerator))


class LogitAttentionPoolingReducer(SoftmaxAttentionReducer):
    """Use the same class logits as pooling values and attention scores.

    Parameters
    ----------
    tau_init : float, optional
        Initial temperature, strictly above the lower bound.
    learnable_temperature : bool, optional
        Register the raw temperature as a trainable parameter.
    stopgrad_attention : bool, optional
        Detach the scores before dividing by the temperature. Gradients
        through the pooled values and any learned temperature remain active.
    accumulator_dtype : torch.dtype, optional
        Precision for image statistics, either float32 or float64.
    mask_resize : bool, optional
        Permit resizing of the optional selection mask.
    mask_resize_mode : str, optional
        Only nearest-neighbor resizing is supported.
    tau_min : float, optional
        Nonnegative lower bound added to the softplus of the raw temperature."""

    def __init__(self, tau_init=1.0, learnable_temperature=False, stopgrad_attention=False,
                 accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest", tau_min=1e-6):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode, stopgrad_attention)
        if not math.isfinite(tau_min) or tau_min < 0 or not math.isfinite(tau_init) or tau_init <= tau_min:
            raise ValueError("tau_init must be finite and greater than tau_min")
        raw = torch.tensor(math.log(math.expm1(tau_init - tau_min)))
        self.tau_min, self.learnable_temperature = float(tau_min), bool(learnable_temperature)
        if learnable_temperature:
            self.raw_tau = nn.Parameter(raw)
        else:
            self.register_buffer("raw_tau", raw)

    @property
    def current_tau(self):
        return self.tau_min + F.softplus(self.raw_tau)

    def _attention_scores(self, values):
        return values

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        values, valid = self._values(inputs, valid_mask, 1)
        scores = self._attention_scores(values)
        if self.stopgrad_attention:
            scores = scores.detach()
        return softmax_statistics(scores / self.current_tau.to(values.dtype), values, valid)


class SigmoidAttentionPoolingReducer(LogitAttentionPoolingReducer):
    """Pool logits using their sigmoid values as attention scores.

    Notes
    -----
    Apply sigmoid before division by temperature and the spatial softmax.
    The values being pooled stay in logit units. Constructor options follow
    LogitAttentionPoolingReducer."""

    def _attention_scores(self, values):
        return values.sigmoid()


