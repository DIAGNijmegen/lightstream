"""Pure helpers for structured outputs and reducer mask slicing."""
import torch

# Compatibility aliases for callers of the former engine helper module.
from lightstream.core.outputs import (
    _count_tensors_in_spec,
    _flatten_output_structure,
    _unflatten_output_structure,
)


from .assembly import _normalize_reducer_mask, _slice_reducer_mask
