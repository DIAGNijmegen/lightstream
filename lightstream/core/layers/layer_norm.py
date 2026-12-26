from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from .amp import custom_bwd, custom_fwd

from lightstream.core.geometry import Box, Lost


class ChannelLayerNorm(nn.Module):
    """Apply layer normalization across channels for NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self._streaming_statistics_passthrough = False
        self.norm = nn.LayerNorm(num_channels, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"ChannelLayerNorm expects 4D NCHW input, got {x.ndim}D input with shape {tuple(x.shape)}.")
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"ChannelLayerNorm expected {self.num_channels} channels at dimension 1, "
                f"got {x.shape[1]} channels for input shape {tuple(x.shape)}."
            )
        if self._streaming_statistics_passthrough:
            return x

        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class StreamingChannelLayerNormF(torch.autograd.Function):
    @staticmethod
    @custom_fwd(device_type="cuda", cast_inputs=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16)
    def forward(ctx, inpt, weight, bias, num_channels, eps, grad_lost, seen_indices, output_stride, input_loc):
        ctx.num_channels = num_channels
        ctx.eps = eps
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.grad_lost = grad_lost
        ctx.seen_indices = seen_indices
        ctx.output_stride = output_stride
        ctx.input_loc = input_loc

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

        centered = inpt - inpt.mean(dim=1, keepdim=True)
        inv_std = torch.rsqrt(centered.pow(2).mean(dim=1, keepdim=True) + ctx.eps)
        x_hat = centered * inv_std

        grad_in = None
        if ctx.needs_input_grad[0]:
            grad_norm = grad_output
            if weight is not None:
                grad_norm = grad_norm * weight.to(dtype=grad_output.dtype).view(1, -1, 1, 1)

            channels = inpt.shape[1]
            grad_mean = grad_norm.mean(dim=1, keepdim=True)
            grad_xhat_mean = (grad_norm * x_hat).mean(dim=1, keepdim=True)
            grad_in = (grad_norm - grad_mean - x_hat * grad_xhat_mean) * inv_std

        grad_weight = grad_bias = None
        # Output-query ownership is resolved downstream before replay reaches
        # this point.  Every remaining value is therefore a real contribution,
        # including halo positions used as keys/values by an owned neighborhood
        # query.  Filtering by activation coordinates here would incorrectly
        # discard those partial affine gradients.
        if ctx.has_weight:
            grad_weight = (grad_output * x_hat).sum(dim=(0, 2, 3)).to(dtype=ctx.weight_dtype)
        if ctx.has_bias:
            grad_bias = grad_output.sum(dim=(0, 2, 3)).to(dtype=ctx.bias_dtype)

        return grad_in, grad_weight, grad_bias, None, None, None, None, None, None


channel_layer_norm = StreamingChannelLayerNormF.apply


class StreamingChannelLayerNorm(nn.Module):
    """Streaming channel layer normalization for NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        self.norm = nn.LayerNorm(num_channels, eps=eps, elementwise_affine=elementwise_affine)

        self.grad_lost = Lost(0, 0, 0, 0)
        self.output_stride = torch.tensor([1, 1, 1])
        self.reset()

    @property
    def weight(self) -> nn.Parameter | None:
        return self.norm.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.norm.bias

    def reset(self):
        self.seen_indices = Box(0, 0, 0, 0, None)
        self.input_loc = Box(0, 0, 0, 0, None)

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

        weight = self.norm.weight if self.elementwise_affine else None
        bias = self.norm.bias if self.elementwise_affine else None

        return channel_layer_norm(
            x,
            weight,
            bias,
            self.num_channels,
            self.eps,
            self.grad_lost,
            self.seen_indices,
            self.output_stride,
            self.input_loc,
        )

    reference_type = ChannelLayerNorm

    @classmethod
    def from_reference(cls, module, geometry):
        """Install while retaining the original normalization and its parameters."""
        if not isinstance(module, ChannelLayerNorm) or type(module.norm) is not nn.LayerNorm:
            raise TypeError("channel normalization requires an exact nn.LayerNorm child; replace custom subclasses before installation")
        norm = module.norm
        if any(getattr(norm, name, None) for name in (
                "_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")):
            raise ValueError("channel normalization child hooks are unsupported; remove them before installation")
        if tuple(norm.normalized_shape) != (module.num_channels,):
            raise ValueError("channel normalization requires normalized_shape equal to num_channels")
        mod = cls(module.num_channels, norm.eps, norm.elementwise_affine)
        mod.norm = norm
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
            mod.norm.bias.requires_grad = module.norm.bias.requires_grad
        mod.norm.load_state_dict(module.norm.state_dict())
        return mod

    def to_channel_layer_norm(self) -> ChannelLayerNorm:
        mod = ChannelLayerNorm(self.num_channels, self.eps, self.elementwise_affine)
        if self.elementwise_affine:
            mod = mod.to(self.norm.weight.device, non_blocking=True)
            mod = mod.to(self.norm.weight.dtype)
            mod.norm.weight.requires_grad = self.norm.weight.requires_grad
            mod.norm.bias.requires_grad = self.norm.bias.requires_grad
        mod.norm.load_state_dict(self.norm.state_dict())
        return mod
