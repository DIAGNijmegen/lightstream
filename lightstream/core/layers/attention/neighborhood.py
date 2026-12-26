"""NCHW adapters for NHWC neighborhood attention backends."""

from __future__ import annotations

from importlib import import_module

import torch
from torch import nn
from ..amp import custom_bwd, custom_fwd

from lightstream.core.geometry import Box, Lost


def _pair(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"expected a scalar or pair, got {value!r}")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _make_attention(backend, compile_mode, **kwargs):
    """Select a compatible backend once, without hiding execution failures."""
    if backend not in {"auto", "natten", "flex"}:
        raise ValueError("attention_backend must be auto, natten, or flex")
    if compile_mode not in {"auto", "eager", "kernel", "module"}:
        raise ValueError("attention_compile must be auto, eager, kernel, or module")
    if backend != "flex":
        import inspect
        import re
        try:
            natten = import_module("natten")
            cls = natten.NeighborhoodAttention2D
            version = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[+]\S+)?", natten.__version__)
            signature = inspect.signature(cls)
            signature.bind(**kwargs)
            compatible = bool(version and tuple(map(int, version.groups())) == (0, 17, 5))
        except (ImportError, AttributeError, ValueError, TypeError):
            compatible = False
        if compatible:
            return cls(**kwargs), "natten"
        if backend == "natten":
            raise ImportError("NATTEN 0.17.5 with the compatible NeighborhoodAttention2D constructor is required")
    from .flex import FlexNeighborhoodAttention2D
    return FlexNeighborhoodAttention2D(**kwargs, attention_compile=compile_mode), "flex"


class NeighborhoodAttention2D(nn.Module):
    """NCHW-facing wrapper around a neighborhood attention backend.

    Pass ``attention`` to adapt an existing NHWC module. Otherwise, backend
    selection occurs once at construction. Flex keeps NATTEN parameter names;
    ``attention_compile`` controls its execution scope without changing keys.
    """

    def __init__(self, dim=None, *, attention=None, attention_backend="auto",
                 attention_compile="auto", **kwargs):
        super().__init__()
        if attention is not None and (dim is not None or kwargs):
            raise ValueError("pass either `attention` or NATTEN constructor arguments, not both")
        if attention is None:
            if dim is None:
                raise TypeError("`dim` is required when `attention` is not supplied")
            attention, self.attention_backend = _make_attention(
                attention_backend, attention_compile, dim=dim, **kwargs
            )
        else:
            self.attention_backend = "provided"
        self.attention = attention
        self._set_spatial_metadata()

    def _set_spatial_metadata(self):
        kernel = _pair(getattr(self.attention, "kernel_size", 3))
        dilation = _pair(getattr(self.attention, "dilation", 1) or 1)
        if kernel[0] % 2 == 0 or kernel[1] % 2 == 0:
            raise ValueError("streaming neighborhood attention requires odd kernel sizes")
        self.kernel_size = kernel
        self.dilation = dilation
        self.stride = (1, 1)
        radius_h = dilation[0] * (kernel[0] - 1) // 2
        radius_w = dilation[1] * (kernel[1] - 1) // 2
        self.directional_spatial_support = Lost(radius_h, radius_w, radius_h, radius_w)
        self.padding = (radius_h, radius_w)
        # A concise alias for consumers which do not need to distinguish the
        # forward support from other module metadata.
        self.spatial_support = self.directional_spatial_support

    @classmethod
    def from_natten(cls, module: nn.Module) -> "NeighborhoodAttention2D":
        return cls(attention=module)

    def to_natten(self) -> nn.Module:
        return self.attention

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.ndim != 4:
            raise ValueError(f"expected an NCHW rank-4 tensor, got shape {tuple(input.shape)}")
        output = self.attention(input.permute(0, 2, 3, 1).contiguous())
        return output.permute(0, 3, 1, 2).contiguous()


class StreamingNeighborhoodAttention2D(NeighborhoodAttention2D):
    """Streaming form of :class:`NeighborhoodAttention2D`.

    Lightstream supplies overlapping halo tiles and retains unique valid query
    regions.  The selected backend computes both forward and backward math. The
    small autograd boundary below only de-duplicates global queries when an
    uneven final tile is shifted back and overlaps its predecessor; gradients
    from retained queries continue to flow through every key and value.
    """

    reference_type = NeighborhoodAttention2D

    def __init__(self, dim=None, *, attention=None, **kwargs):
        super().__init__(dim, attention=attention, **kwargs)
        self.grad_lost = self.directional_spatial_support
        self.output_stride = torch.tensor([1, 1, 1], dtype=torch.long)
        self.reset()

    @classmethod
    def from_reference(cls, module: NeighborhoodAttention2D, geometry=None):
        """Share the backend and install optional directional geometry.

        ``geometry`` is a mapping with optional ``grad_lost`` and
        ``output_stride`` entries, in feature positions and input-pixel stride
        respectively. The one-argument form remains valid for legacy callers.
        """
        converted = cls(attention=module.attention)
        converted.attention_backend = module.attention_backend
        converted._parameters = module._parameters.copy()
        converted._buffers = module._buffers.copy()
        converted._modules = module._modules.copy()
        converted._non_persistent_buffers_set = module._non_persistent_buffers_set.copy()
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                     "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
                     "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"):
            if hasattr(module, name):
                setattr(converted, name, getattr(module, name))
        converted._is_full_backward_hook = module._is_full_backward_hook
        converted.training = module.training
        object.__setattr__(converted, "_reference", module)
        if geometry is not None:
            converted.grad_lost = geometry.get("grad_lost", converted.grad_lost)
            converted.output_stride = geometry.get("output_stride", converted.output_stride)
        return converted

    def to_reference(self) -> NeighborhoodAttention2D:
        """Restore the original wrapper and shared backend when available."""
        converted = getattr(self, "_reference", None)
        if converted is None:
            converted = NeighborhoodAttention2D(attention=self.attention)
        converted._parameters = self._parameters.copy()
        converted._buffers = self._buffers.copy()
        converted._modules = self._modules.copy()
        converted._non_persistent_buffers_set = self._non_persistent_buffers_set.copy()
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                     "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
                     "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"):
            if hasattr(self, name):
                setattr(converted, name, getattr(self, name))
        converted._is_full_backward_hook = self._is_full_backward_hook
        converted.attention_backend = self.attention_backend
        converted.training = self.training
        return converted

    def begin_image(self, plan):
        """Start a new image with no prior query cursor or tile location."""
        self.reset()

    def end_image(self, plan):
        """Clear image-local query state after all passes complete."""
        self.reset()

    def begin_pass(self, plan, phase):
        """Start each traversal with an empty query cursor."""
        self.reset()

    def begin_tile(self, context):
        """Snapshot input-image coordinates for this tile's replay."""
        box = context.input_box
        self.input_loc = Box(box.y, box.height, box.x, box.width, box.sides)

    def end_tile(self, context):
        """Drop the current tile location without changing saved snapshots."""
        self.input_loc = None

    def reset(self):
        self.seen_indices = Box(0, 0, 0, 0, None)
        self.input_loc = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.input_loc is None or not torch.is_grad_enabled():
            return super().forward(input)
        parameters = tuple(self.attention.parameters())
        return _StreamingNeighborhoodAttentionFunction.apply(
            input,
            self.attention,
            self.seen_indices,
            self.input_loc,
            self.grad_lost,
            self.output_stride,
            *parameters,
        )


class _StreamingNeighborhoodAttentionFunction(torch.autograd.Function):
    """Recompute attention after output ownership has already been assigned.

    ``StreamingEngine`` selects the globally owned output queries before invoking
    autograd for a replay tile.  Consequently ``grad_output`` is already the
    exact gradient which must reach the attention operand of a residual merge.
    Applying the attention module's own rectangular ``seen`` filter here would
    assign ownership a second time.  In particular, that loses gradients after
    two residual branches have first been summed at a shared tensor.

    The recomputation deliberately returns its complete input gradient.  Values
    in a neighbouring tile's *output* ownership region can be key/value halo
    dependencies of this tile's owned queries and therefore must accumulate in
    the global input rather than being de-duplicated.
    """

    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(ctx, input, attention, seen, input_loc, grad_lost, output_stride, *parameters):
        ctx.attention = attention
        ctx.seen = seen
        ctx.input_loc = input_loc
        ctx.grad_lost = grad_lost
        ctx.output_stride = output_stride
        ctx.save_for_backward(input, *parameters)
        with torch.no_grad():
            output = attention(input.permute(0, 2, 3, 1).contiguous())
            return output.permute(0, 3, 1, 2).contiguous()

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        input, *parameters = ctx.saved_tensors
        with torch.enable_grad():
            replay_input = input.detach().requires_grad_(True)
            replay = ctx.attention(
                replay_input.permute(0, 2, 3, 1).contiguous()
            )
            replay = replay.permute(0, 3, 1, 2).contiguous()
            trainable_indices = [index for index, parameter in enumerate(parameters) if parameter.requires_grad]
            requested = (replay_input, *(parameters[index] for index in trainable_indices))
            gradients = torch.autograd.grad(
                replay,
                requested,
                grad_output,
                allow_unused=True,
            )
            input_gradient, *parameter_gradients = gradients
        parameter_grads = [None] * len(parameters)
        for index, gradient in zip(trainable_indices, parameter_gradients):
            parameter_grads[index] = gradient
        return (input_gradient, None, None, None, None, None, *parameter_grads)


# Explicit aliases make the layout contract discoverable and retain a short
# spelling for model conversion code.
NCHWNeighborhoodAttention2D = NeighborhoodAttention2D
StreamingNeighborhoodAttention = StreamingNeighborhoodAttention2D


__all__ = [
    "NCHWNeighborhoodAttention2D",
    "NeighborhoodAttention2D",
    "StreamingNeighborhoodAttention",
    "StreamingNeighborhoodAttention2D",
]
