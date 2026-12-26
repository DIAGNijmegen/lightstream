"""Internal bridge between tile traversal and reducer statistics."""

import torch
from torch import nn
from dataclasses import dataclass, field
from lightstream.core.geometry import claim_output_region
from .base import AdditiveReducer, capture_spatial_inputs


@dataclass
class ReducerRunState:
    statistics: tuple | None = None
    statistic_gradients: tuple | None = None
    result_correction: torch.Tensor | None = None
    output_size: tuple | None = None
    forward_claimed_boxes: list = field(default_factory=list)
    backward_claimed_boxes: list = field(default_factory=list)
    output_dtype: torch.dtype | None = None
    device: torch.device | None = None
    debug_replay: bool = False
    assignments: list = field(default_factory=list)
    replay_cursor: int = 0


class ReducerAdapter(nn.Module):
    """Retain a reducer while exposing ordered streaming payloads."""

    reference_type = AdditiveReducer

    @classmethod
    def from_reference(cls, module, geometry):
        """Bind a terminal reducer without copying its parameters."""
        if not isinstance(module, AdditiveReducer):
            raise TypeError("expected an AdditiveReducer reference")
        adapter = cls(module)
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                     "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
                     "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"):
            if hasattr(module, name):
                setattr(adapter, name, getattr(module, name))
        adapter._is_full_backward_hook = module._is_full_backward_hook
        adapter.training = module.training
        return adapter

    def to_reference(self):
        """Restore the same reducer object with current registered state."""
        self.reducer._parameters = self._parameters.copy()
        self.reducer._buffers = self._buffers.copy()
        self.reducer._modules = self._modules.copy()
        self.reducer._non_persistent_buffers_set = self._non_persistent_buffers_set.copy()
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                     "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
                     "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"):
            if hasattr(self, name):
                setattr(self.reducer, name, getattr(self, name))
        self.reducer._is_full_backward_hook = self._is_full_backward_hook
        self.reducer.training = self.training
        return self.reducer
    def new_run_state(self):
        return ReducerRunState()

    def bind_run_state(self, state):
        self.state = state
    def __init__(self, reducer):
        super().__init__()
        self.bind_run_state(self.new_run_state())
        object.__setattr__(self, "reducer", reducer)
        for name, parameter in reducer._parameters.items():
            self.register_parameter(name, parameter)
        for name, buffer in reducer._buffers.items():
            self.register_buffer(name, buffer, persistent=name not in reducer._non_persistent_buffers_set)
        for name, module in reducer._modules.items():
            self.add_module(name, module)
        self.mask_resize = reducer.mask_resize
        self.mask_resize_mode = reducer.mask_resize_mode
        self.state.statistics = None
        self.state.statistic_gradients = None
        self.state.result_correction = None
        self._last_output = None
        self._last_inputs = None

    def _apply(self, function, recurse=True):
        super()._apply(function, recurse=recurse)
        self.reducer._parameters.update(self._parameters)
        self.reducer._buffers.update(self._buffers)
        return self

    def train(self, mode=True):
        super().train(mode)
        self.reducer.training = mode
        return self

    @staticmethod
    def _parse_reducer_input_tiles(reducer_input_tiles):
        return (reducer_input_tiles,) if isinstance(reducer_input_tiles, torch.Tensor) else tuple(reducer_input_tiles)

    def start_stream(self, output_height, output_width, batch_size, channels, device, dtype, debug_replay=False):
        self.state.output_size = (output_height, output_width)
        self.state.forward_claimed_boxes = []
        self.state.backward_claimed_boxes = []
        self.state.output_dtype = dtype
        self.state.device = device
        self.state.debug_replay = bool(debug_replay)
        self.state.assignments = []
        self.state.replay_cursor = 0
        self.init_reduction_state()

    def start_backward_replay(self):
        self.state.backward_claimed_boxes = []
        self.state.replay_cursor = 0

    def claim_backward_region(self, dst_box, valid_mask=None):
        return self._claim_region(dst_box, valid_mask, self.state.backward_claimed_boxes, self.state.device)

    def validate_backward_replay_consumed(self, *, head_idx):
        if self.state.debug_replay and self.state.replay_cursor != len(self.state.assignments):
            raise RuntimeError(f"Reducer assignment replay incomplete for head {head_idx}")

    def finish_stream(self):
        return self.finalize_from_state()

    def forward(self, *inputs, mask=None):
        reducer_input_tiles = capture_spatial_inputs(inputs)
        self._last_inputs = reducer_input_tiles
        self._last_output = reducer_input_tiles[0]
        return reducer_input_tiles[0] if len(reducer_input_tiles) == 1 else reducer_input_tiles

    def to_reducer(self):
        return self.reducer

    def init_reduction_state(self, **kwargs):
        self.state.statistics = None
        self.state.statistic_gradients = None
        self.state.result_correction = None

    def _claim_region(self, dst_box, user_mask, claimed_boxes, device):
        return claim_output_region(dst_box, user_mask, claimed_boxes, self.state.output_size, device)

    def accumulate_stream_tile(self, trimmed_output, tile_y, tile_x, sides, dst_box, user_mask=None):
        reducer_input_tiles = self._parse_reducer_input_tiles(trimmed_output)
        if self.state.debug_replay:
            self.state.assignments.append((int(tile_y), int(tile_x), tuple(reducer_input_tiles[0].shape[-2:]), len(reducer_input_tiles)))
        mask = self._claim_region(dst_box, user_mask, self.state.forward_claimed_boxes, reducer_input_tiles[0].device)
        statistics = self.reducer._compute_statistics(reducer_input_tiles, mask)
        statistics = tuple(value.detach() if isinstance(value, torch.Tensor) else value for value in statistics)
        if self.state.statistics is None:
            self.state.statistics = statistics
        elif hasattr(self.reducer, "_merge_statistics"):
            self.state.statistics = self.reducer._merge_statistics(self.state.statistics, statistics)
        else:
            self.state.statistics = tuple(a + b for a, b in zip(self.state.statistics, statistics))

    def finalize_from_state(self):
        if self.state.statistics is None:
            raise RuntimeError("No tile statistics were accumulated")
        result = self.reducer.compute_image_result(*self.state.statistics)
        if not isinstance(result, torch.Tensor):
            raise TypeError("A reducer must return exactly one Tensor")
        return result.to(self.state.output_dtype)

    def build_backward_pair(self, trimmed_output, gradient, *, input_y, input_x, sides, valid_mask=None):
        reducer_input_tiles = self._parse_reducer_input_tiles(trimmed_output)
        if self.state.debug_replay:
            assignment = (int(input_y), int(input_x), tuple(reducer_input_tiles[0].shape[-2:]), len(reducer_input_tiles))
            if self.state.replay_cursor >= len(self.state.assignments) or self.state.assignments[self.state.replay_cursor] != assignment:
                raise RuntimeError("Reducer assignment replay mismatch")
            self.state.replay_cursor += 1
        if self.state.statistic_gradients is None:
            with torch.enable_grad():
                leaves = tuple(x.detach().requires_grad_(True) if isinstance(x, torch.Tensor) and (x.is_floating_point() or x.is_complex()) else x for x in self.state.statistics)
                result = self.reducer.compute_image_result(*leaves)
                differentiable = [x for x in leaves if isinstance(x, torch.Tensor) and x.requires_grad]
                gradients = iter(torch.autograd.grad(result, differentiable, gradient, retain_graph=True, allow_unused=True))
                self.state.statistic_gradients = tuple(next(gradients) if isinstance(x, torch.Tensor) and x.requires_grad else None for x in leaves)
                self.state.result_correction = (result * gradient).sum()
        stats = self.reducer._compute_statistics(reducer_input_tiles, valid_mask)
        if hasattr(self.reducer, "_replay_statistics"):
            stats = self.reducer._replay_statistics(stats, self.state.statistics)
        surrogate = sum((x * g.detach()).sum() for x, g in zip(stats, self.state.statistic_gradients) if g is not None)
        if self.state.result_correction is not None:
            surrogate = surrogate + self.state.result_correction
            self.state.result_correction = None
        return surrogate, torch.ones_like(surrogate)

    def release_slide_state(self):
        self.state.statistics = None
        self.state.statistic_gradients = None
        self.state.result_correction = None
        self.state.forward_claimed_boxes = []
        self.state.backward_claimed_boxes = []
        self.state.output_size = None
        self.state.assignments = []
