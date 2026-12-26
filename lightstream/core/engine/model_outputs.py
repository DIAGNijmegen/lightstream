"""Compatibility entry point for output assembly until forward and replay migrate."""

from .assembly import (
    B_DIM, Box, H_DIM, MappingProxyType, ModelOutputsMixin, Sides, W_DIM,
    _count_tensors_in_spec, _flatten_output_structure, _is_backward_streaming_module,
    _normalize_reducer_mask, _resize_nearest_bool_mask, _slice_reducer_mask,
    _unflatten_output_structure, torch,
)
