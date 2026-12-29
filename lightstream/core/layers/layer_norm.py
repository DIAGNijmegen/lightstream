from __future__ import annotations

from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from .amp import custom_bwd, custom_fwd


class ChannelLayerNorm(nn.Module):
    """Apply layer normalization across channels for NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.norm = nn.LayerNorm(num_channels, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"ChannelLayerNorm expects 4D NCHW input, got {x.ndim}D input with shape {tuple(x.shape)}.")
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"ChannelLayerNorm expected {self.num_channels} channels at dimension 1, "
                f"got {x.shape[1]} channels for input shape {tuple(x.shape)}."
            )
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class StreamingChannelLayerNormF(torch.autograd.Function):
    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(ctx, inpt, weight, bias, num_channels, eps):
        ctx.eps = eps
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.bias_dtype = bias.dtype if bias is not None else None

        tensors = (inpt, weight) if weight is not None else (inpt,)
        ctx.save_for_backward(*tensors)

        out = F.layer_norm(inpt.permute(0, 2, 3, 1), (num_channels,), weight, bias, eps)
        return out.permute(0, 3, 1, 2)

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        inpt = saved[0]
        weight = saved[1] if ctx.has_weight else None

        # LayerNorm accumulates half and bfloat16 statistics in float32.
        # Keep the original precision for float32 and float64 inputs.
        work_dtype = torch.float32 if inpt.dtype in (torch.float16, torch.bfloat16) else inpt.dtype
        value = inpt.to(dtype=work_dtype)
        gradient = grad_output.to(dtype=work_dtype)
        centered = value - value.mean(dim=1, keepdim=True)
        inv_std = torch.rsqrt(centered.pow(2).mean(dim=1, keepdim=True) + ctx.eps)
        x_hat = centered * inv_std

        grad_in = None
        if ctx.needs_input_grad[0]:
            grad_norm = gradient
            if weight is not None:
                grad_norm = grad_norm * weight.to(dtype=work_dtype).view(1, -1, 1, 1)

            grad_mean = grad_norm.mean(dim=1, keepdim=True)
            grad_xhat_mean = (grad_norm * x_hat).mean(dim=1, keepdim=True)
            grad_in = ((grad_norm - grad_mean - x_hat * grad_xhat_mean) * inv_std).to(dtype=inpt.dtype)

        grad_weight = grad_bias = None
        # Output-query ownership is resolved downstream before replay reaches
        # this point.  Every remaining value is therefore a real contribution,
        # including halo positions used as keys/values by an owned neighborhood
        # query.  Filtering by activation coordinates here would incorrectly
        # discard those partial affine gradients.
        if ctx.has_weight:
            grad_weight = (gradient * x_hat).sum(dim=(0, 2, 3)).to(dtype=ctx.weight_dtype)
        if ctx.has_bias:
            grad_bias = gradient.sum(dim=(0, 2, 3)).to(dtype=ctx.bias_dtype)

        return grad_in, grad_weight, grad_bias, None, None


channel_layer_norm = StreamingChannelLayerNormF.apply


def _streaming_norm_forward(norm, x):
    """Run the specialized adjoint while preserving the child's module hooks."""
    if x.ndim != 4:
        return F.layer_norm(x, norm.normalized_shape, norm.weight, norm.bias, norm.eps)
    result = channel_layer_norm(
        x.permute(0, 3, 1, 2), norm.weight, norm.bias,
        norm.normalized_shape[0], norm.eps,
    )
    return result.permute(0, 2, 3, 1)


class StreamingChannelLayerNorm(nn.Module):
    """Streaming channel layer normalization for NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        self.norm = nn.LayerNorm(num_channels, eps=eps, elementwise_affine=elementwise_affine)
        self.norm.forward = MethodType(_streaming_norm_forward, self.norm)

    @property
    def weight(self) -> nn.Parameter | None:
        return self.norm.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.norm.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"StreamingChannelLayerNorm expects 4D NCHW input, got {x.ndim}D input with shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"StreamingChannelLayerNorm expected {self.num_channels} channels at dimension 1, "
                f"got {x.shape[1]} channels for input shape {tuple(x.shape)}."
            )

        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    reference_type = ChannelLayerNorm

    @classmethod
    def from_reference(cls, module, geometry):
        """Install while retaining the original normalization and its parameters."""
        if not isinstance(module, ChannelLayerNorm) or type(module.norm) is not nn.LayerNorm:
            raise TypeError("channel normalization requires an exact nn.LayerNorm child; replace custom subclasses before installation")
        norm = module.norm
        bound_forward = norm.__dict__.get("forward")
        if "forward" in norm.__dict__ and getattr(bound_forward, "__func__", None) is not _streaming_norm_forward:
            raise ValueError("channel normalization child with overridden forward is unsupported")
        if tuple(norm.normalized_shape) != (module.num_channels,):
            raise ValueError("channel normalization requires normalized_shape equal to num_channels")
        mod = cls(module.num_channels, norm.eps, norm.elementwise_affine)
        mod.norm = norm
        norm._lightstream_norm_users = getattr(norm, "_lightstream_norm_users", 0) + 1
        norm.forward = MethodType(_streaming_norm_forward, norm)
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
        """Restore the original wrapper and retain current child and mode."""
        module = getattr(self, "_reference_module", None)
        if module is None:
            module = ChannelLayerNorm(self.num_channels, self.eps, self.elementwise_affine)
        module.norm = self.norm
        users = getattr(self.norm, "_lightstream_norm_users", 0)
        if users > 1:
            self.norm._lightstream_norm_users = users - 1
        else:
            self.norm.__dict__.pop("_lightstream_norm_users", None)
            self.norm.__dict__.pop("forward", None)
        module.num_channels = self.num_channels
        module.eps = self.eps
        module.elementwise_affine = self.elementwise_affine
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
    def from_channel_layer_norm(cls, module: ChannelLayerNorm) -> "StreamingChannelLayerNorm":
        if not isinstance(module.norm, nn.LayerNorm):
            raise TypeError(
                "StreamingChannelLayerNorm.from_channel_layer_norm expected "
                f"module.norm to be nn.LayerNorm, got {type(module.norm).__name__}."
            )

        mod = cls(module.num_channels, module.eps, module.elementwise_affine)
        if module.elementwise_affine:
            mod = mod.to(module.norm.weight.device, non_blocking=True)
            mod = mod.to(module.norm.weight.dtype)
            mod.norm.weight.requires_grad = module.norm.weight.requires_grad
            if module.norm.bias is None:
                mod.norm.bias = None
            else:
                mod.norm.bias.requires_grad = module.norm.bias.requires_grad
        mod.norm.load_state_dict(module.norm.state_dict())
        return mod

    def to_channel_layer_norm(self) -> ChannelLayerNorm:
        mod = ChannelLayerNorm(self.num_channels, self.eps, self.elementwise_affine)
        if self.elementwise_affine:
            mod = mod.to(self.norm.weight.device, non_blocking=True)
            mod = mod.to(self.norm.weight.dtype)
            mod.norm.weight.requires_grad = self.norm.weight.requires_grad
            if self.norm.bias is None:
                mod.norm.bias = None
            else:
                mod.norm.bias.requires_grad = self.norm.bias.requires_grad
        mod.norm.load_state_dict(self.norm.state_dict())
        return mod
