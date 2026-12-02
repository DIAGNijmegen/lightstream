"""Whole-image reducers built from compact, mergeable tile statistics."""

from abc import ABC, abstractmethod
import math
import torch
from torch import nn
import torch.nn.functional as F
from .utils import prepare_spatial_mask, resolve_accumulator_dtype


class AdditiveReducer(nn.Module, ABC):
    """Define tile statistics and map their image-wide sum to one tensor."""

    def __init__(self, accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest"):
        super().__init__()
        self.accumulator_dtype = accumulator_dtype
        self.mask_resize = mask_resize
        self.mask_resize_mode = mask_resize_mode
        self._streaming_passthrough = False

    @property
    def _streaming_passthrough(self):
        return self._capture_for_probe

    @_streaming_passthrough.setter
    def _streaming_passthrough(self, enabled):
        self._capture_for_probe = bool(enabled)
        if not enabled:
            self._last_inputs = None
            self._last_output = None

    @abstractmethod
    def compute_tile_statistics(self, *inputs, valid_mask=None):
        """Return compact additive statistics; aligned NHW inputs arrive as N1HW."""

    @abstractmethod
    def compute_image_result(self, *statistics):
        """Map the sum of tile statistics to the image result."""

    def forward(self, *inputs, mask=None):
        if self._streaming_passthrough:
            reducer_input_tiles = capture_spatial_inputs(inputs)
            self._last_inputs, self._last_output = reducer_input_tiles, reducer_input_tiles[0]
            return reducer_input_tiles[0] if len(reducer_input_tiles) == 1 else reducer_input_tiles
        statistics = self._compute_statistics(inputs, mask)
        result = self.compute_image_result(*statistics)
        if not isinstance(result, torch.Tensor):
            raise TypeError("A reducer must return exactly one Tensor")
        return result.to(inputs[0].dtype)

    def _compute_statistics(self, inputs, valid_mask):
        if not inputs or not isinstance(inputs[0], torch.Tensor) or inputs[0].ndim != 4:
            raise ValueError("Reducer input must be an NCHW tensor")
        reference = inputs[0]
        dtype = resolve_accumulator_dtype(self.accumulator_dtype, reference.dtype)
        normalized = (torch.ones((reference.shape[0], 1, *reference.shape[-2:]), device=reference.device, dtype=torch.bool)
                      if valid_mask is None else prepare_spatial_mask(valid_mask, reference, mask_resize=self.mask_resize,
                                                                      mask_resize_mode=self.mask_resize_mode))
        converted = tuple(value.to(dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value
                          for value in inputs)
        return self.compute_tile_statistics(*capture_spatial_inputs(converted), valid_mask=normalized)

    def _values(self, inputs, mask, arity):
        if len(inputs) != arity:
            raise ValueError(f"{type(self).__name__} expects {arity} inputs, got {len(inputs)}")
        x = inputs[0]
        if x.ndim != 4:
            raise ValueError("Reducer input must be an NCHW tensor")
        dtype = resolve_accumulator_dtype(self.accumulator_dtype, x.dtype)
        # _compute_statistics prepares masks once for both built-ins and custom
        # reducers. Direct calls without a mask cover the entire tile.
        valid = (torch.ones((x.shape[0], 1, *x.shape[-2:]), device=x.device, dtype=torch.bool)
                 if mask is None else mask)
        return x.to(dtype), valid


def capture_spatial_inputs(inputs):
    """Keep distinct tensor identities and expose NHW fields as N1HW tiles."""
    reference = inputs[0]
    reducer_input_tiles = []
    for index, value in enumerate(inputs):
        if (index and value.ndim == 3 and reference.ndim == 4
                and value.shape[0] == reference.shape[0]
                and value.shape[-2:] == reference.shape[-2:]):
            value = value.unsqueeze(1)
        reducer_input_tiles.append(value.view_as(value))
    return tuple(reducer_input_tiles)


def spatial_sum(x):
    return x.sum((-2, -1), keepdim=True)

def normalize_attention_logits(logits, reference):
    if logits.ndim == 3:
        logits = logits[:, None]
    if (logits.ndim != 4 or logits.shape[0] != reference.shape[0]
            or logits.shape[-2:] != reference.shape[-2:]
            or logits.shape[1] not in (1, reference.shape[1])):
        raise ValueError("Attention logits must have shape [N,1|C,H,W] or [N,H,W]")
    return logits.mean(dim=1, keepdim=True) if logits.shape[1] != 1 else logits


def softmax_statistics(logits, values, valid):
    """Produce stable shifted softmax statistics for a tile."""
    masked = torch.where(valid, logits, torch.finfo(logits.dtype).min)
    maximum = masked.amax((-2, -1), keepdim=True).detach()
    weight = torch.where(valid, (masked - maximum).exp(), torch.zeros_like(masked))
    return maximum, spatial_sum(weight), spatial_sum(weight * values)


