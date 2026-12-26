from __future__ import annotations

from collections.abc import Iterable
import torch
import torch.nn as nn
from .amp import custom_bwd, custom_fwd

from lightstream.core.geometry import Box, Lost


def _normalize_weight_shape(shape: int | Iterable[int] | torch.Size) -> torch.Size:
    if isinstance(shape, torch.Size):
        values = tuple(shape)
    elif isinstance(shape, int):
        values = (shape,)
    elif isinstance(shape, Iterable):
        values = tuple(shape)
    else:
        raise TypeError(
            "LayerScale shape must be an int, tuple/list of ints, or torch.Size; "
            f"got {type(shape).__name__}."
        )

    if not all(isinstance(dim, int) for dim in values):
        raise TypeError(f"LayerScale shape must contain only ints, got {values!r}.")
    if any(dim < 0 for dim in values):
        raise ValueError(
            f"LayerScale shape dimensions must be non-negative, got {values!r}."
        )
    return torch.Size(values)


def _broadcast_error(
    module_name: str, x: torch.Tensor, scale: torch.Tensor
) -> ValueError:
    return ValueError(
        f"{module_name} scale with shape {tuple(scale.shape)} cannot broadcast to input shape {tuple(x.shape)}. "
        "Choose a scale shape compatible with PyTorch broadcasting, for example (1,), (C,), or (1, C, 1, 1)."
    )


class LayerScale(nn.Module):
    """Learnable multiplicative scale with PyTorch broadcasting semantics."""

    def __init__(
        self, shape: int | Iterable[int] | torch.Size, init_value: float = 0.0
    ):
        super().__init__()
        self.shape = _normalize_weight_shape(shape)
        self.init_value = init_value
        self.weight = nn.Parameter(torch.full(self.shape, init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            return x * self.weight
        except RuntimeError as error:
            raise _broadcast_error(type(self).__name__, x, self.weight) from error


class StreamingLayerScaleF(torch.autograd.Function):
    @staticmethod
    @custom_fwd(
        device_type="cuda",
        cast_inputs=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
    )
    def forward(ctx, inpt, weight, grad_lost, seen_indices, output_stride, input_loc):
        ctx.grad_lost = grad_lost
        ctx.seen_indices = seen_indices
        ctx.output_stride = output_stride
        ctx.input_loc = input_loc
        ctx.save_for_backward(inpt, weight)
        return inpt * weight

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        inpt, weight = ctx.saved_tensors

        grad_in = (
            grad_output * weight.to(dtype=grad_output.dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_weight = None

        if ctx.needs_input_grad[1]:
            grad_weight = (
                (grad_output * inpt).sum_to_size(weight.shape).to(dtype=weight.dtype)
            )

        return grad_in, grad_weight, None, None, None, None


streaming_layer_scale = StreamingLayerScaleF.apply


class StreamingLayerScale(nn.Module):
    """Streaming variant of :class:`LayerScale` with compatible ``weight`` state dict keys."""

    def __init__(
        self, shape: int | Iterable[int] | torch.Size, init_value: float = 0.0
    ):
        super().__init__()
        self.shape = _normalize_weight_shape(shape)
        self.init_value = init_value
        self.weight = nn.Parameter(torch.full(self.shape, init_value))
        self.grad_lost = Lost(0, 0, 0, 0)
        self.output_stride = torch.tensor([1, 1, 1])
        self.reset()

    def reset(self):
        self.seen_indices = Box(0, 0, 0, 0, None)
        self.input_loc = Box(0, 0, 0, 0, None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            return streaming_layer_scale(
                x,
                self.weight,
                self.grad_lost,
                self.seen_indices,
                self.output_stride,
                self.input_loc,
            )
        except RuntimeError as error:
            raise _broadcast_error(type(self).__name__, x, self.weight) from error

    reference_type = LayerScale

    @classmethod
    def from_reference(cls, module, geometry):
        """Install while retaining the parameter and optimizer bindings."""
        if not isinstance(module, LayerScale):
            raise TypeError("streaming layer scale requires a LayerScale reference")
        mod = cls(module.weight.shape, module.init_value)
        mod.weight = module.weight
        # Share hook registries so existing removable handles remain valid.
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs",
                     "_forward_hooks_always_called", "_forward_pre_hooks",
                     "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks",
                     "_state_dict_pre_hooks", "_load_state_dict_pre_hooks",
                     "_load_state_dict_post_hooks"):
            if hasattr(module, name):
                setattr(mod, name, getattr(module, name))
        mod._is_full_backward_hook = module._is_full_backward_hook
        mod._buffers = module._buffers.copy()
        mod._non_persistent_buffers_set = module._non_persistent_buffers_set.copy()
        for name, parameter in module._parameters.items():
            mod._parameters[name] = parameter
        for name, child in module._modules.items():
            mod._modules[name] = child
        mod.training = module.training
        object.__setattr__(mod, "_reference_module", module)
        return mod

    def to_reference(self):
        """Restore the original wrapper with the current parameter and mode."""
        module = getattr(self, "_reference_module", None)
        if module is None:
            module = LayerScale(self.weight.shape, self.init_value)
        module.weight = self.weight
        module.shape = self.shape
        module.init_value = self.init_value
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs",
                     "_forward_hooks_always_called", "_forward_pre_hooks",
                     "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks",
                     "_state_dict_pre_hooks", "_load_state_dict_pre_hooks",
                     "_load_state_dict_post_hooks"):
            if hasattr(self, name):
                setattr(module, name, getattr(self, name))
        module._is_full_backward_hook = self._is_full_backward_hook
        module._buffers = self._buffers.copy()
        module._non_persistent_buffers_set = self._non_persistent_buffers_set.copy()
        module._parameters = self._parameters.copy()
        module._modules = self._modules.copy()
        module.training = self.training
        return module
    @classmethod
    def from_layer_scale(cls, module: LayerScale) -> "StreamingLayerScale":
        if not isinstance(module, LayerScale):
            raise TypeError(
                f"StreamingLayerScale.from_layer_scale expected LayerScale, got {type(module).__name__}."
            )
        mod = cls(module.weight.shape, module.init_value)
        mod = mod.to(
            device=module.weight.device, dtype=module.weight.dtype, non_blocking=True
        )
        mod.weight.requires_grad = module.weight.requires_grad
        mod.weight.data.copy_(module.weight.data)
        return mod

    def to_layer_scale(self) -> LayerScale:
        mod = LayerScale(self.weight.shape, self.init_value)
        mod = mod.to(
            device=self.weight.device, dtype=self.weight.dtype, non_blocking=True
        )
        mod.weight.requires_grad = self.weight.requires_grad
        mod.weight.data.copy_(self.weight.data)
        return mod
