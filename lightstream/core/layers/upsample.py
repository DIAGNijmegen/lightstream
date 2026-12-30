from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from .amp import custom_bwd, custom_fwd

from lightstream.core.geometry import Box, Lost, H_DIM, W_DIM



class StreamingUpsample2dF(torch.autograd.Function):
    @staticmethod
    @custom_fwd(device_type="cuda", cast_inputs=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16)
    def forward(
        ctx,
        inpt,
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        grad_lost,
        backward_valid_lost,
        upsample_backward_input_lost,
        seen_indices,
        pre_upsample_output_stride,
        output_stride,
        input_loc,
    ):
        ctx.save_for_backward(inpt)
        ctx.size = size
        ctx.scale_factor = scale_factor
        ctx.mode = mode
        ctx.align_corners = align_corners
        ctx.recompute_scale_factor = recompute_scale_factor
        ctx.grad_lost = grad_lost
        ctx.backward_valid_lost = backward_valid_lost
        ctx.upsample_backward_input_lost = upsample_backward_input_lost
        ctx.seen_indices = seen_indices
        ctx.pre_upsample_output_stride = pre_upsample_output_stride
        ctx.output_stride = output_stride
        ctx.input_loc = input_loc
        return F.interpolate(
            inpt,
            size=size,
            scale_factor=scale_factor,
            mode=mode,
            align_corners=align_corners,
            recompute_scale_factor=recompute_scale_factor,
        )

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        (inpt,) = ctx.saved_tensors
        upsample_backward_input_lost = (
            ctx.upsample_backward_input_lost
            if ctx.mode == "bilinear" and ctx.upsample_backward_input_lost is not None
            else ctx.backward_valid_lost or Lost(0, 0, 0, 0)
        )

        if ctx.needs_input_grad[0]:
            with torch.enable_grad():
                inpt_grad = inpt.detach().requires_grad_(True)
                out = F.interpolate(
                    inpt_grad,
                    size=ctx.size,
                    scale_factor=ctx.scale_factor,
                    mode=ctx.mode,
                    align_corners=ctx.align_corners,
                    recompute_scale_factor=ctx.recompute_scale_factor,
                )
                grad_in = torch.autograd.grad(out, inpt_grad, grad_output, retain_graph=False, allow_unused=False)[0]
        else:
            grad_in = None

        if grad_in is not None and ctx.mode != "bilinear":
            sides = ctx.input_loc.sides
            if sides is None:
                raise RuntimeError("StreamingUpsample2d nearest backward requires begin_tile with boundary sides")
            # Nearest-neighbour interpolation has a one-to-one ownership map
            # (modulo replication), so its incomplete low-resolution border
            # can be removed directly. Bilinear interpolation is deliberately
            # excluded: distinct, head-owned output queries in adjacent replay
            # tiles can contribute to the same low-resolution input cell. Such
            # dependency gradients must accumulate rather than be filtered by
            # low-resolution coordinate ownership or completeness.
            input_lost_top = upsample_backward_input_lost.top if not sides.top else 0
            input_lost_bottom = upsample_backward_input_lost.bottom if not sides.bottom else 0
            input_lost_left = upsample_backward_input_lost.left if not sides.left else 0
            input_lost_right = upsample_backward_input_lost.right if not sides.right else 0

            h_end = grad_in.shape[H_DIM] - input_lost_bottom
            w_end = grad_in.shape[W_DIM] - input_lost_right
            masked_grad_in = torch.zeros_like(grad_in)
            if h_end > input_lost_top and w_end > input_lost_left:
                masked_grad_in[:, :, input_lost_top:h_end, input_lost_left:w_end] = grad_in[
                    :, :, input_lost_top:h_end, input_lost_left:w_end
                ]
            grad_in = masked_grad_in

        return grad_in, None, None, None, None, None, None, None, None, None, None, None, None


upsample2d = StreamingUpsample2dF.apply


class StreamingUpsample2d(nn.Module):
    reference_type = nn.Upsample
    _SUPPORTED_MODES = {"nearest", "bilinear"}

    def __init__(
        self,
        size: Optional[tuple[int, int] | int] = None,
        scale_factor: Optional[tuple[float, float] | float] = None,
        mode: str = "nearest",
        align_corners: Optional[bool] = None,
        recompute_scale_factor: Optional[bool] = None,
    ):
        super().__init__()

        if size is None and scale_factor is None:
            raise ValueError("StreamingUpsample2d expects either `size` or `scale_factor`.")
        if mode not in self._SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported upsample mode `{mode}` for StreamingUpsample2d. Supported modes: {sorted(self._SUPPORTED_MODES)}"
            )
        if mode == "nearest" and align_corners is not None:
            raise ValueError("StreamingUpsample2d requires align_corners=None for nearest mode.")
        if mode == "bilinear" and align_corners not in (None, False):
            raise ValueError("StreamingUpsample2d currently supports bilinear mode only with align_corners=False.")

        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners
        self.recompute_scale_factor = recompute_scale_factor

        self.grad_lost = Lost(0, 0, 0, 0)
        self.scale_factor_hw = None
        self.pre_upsample_output_stride = torch.tensor([1, 1, 1])
        self.output_stride = torch.tensor([1, 1, 1])
        self.post_upsample_output_stride = self.output_stride
        self.side_aware_grad_lost = None
        self.backward_valid_lost = Lost(0, 0, 0, 0)
        self.upsample_backward_input_lost = None
        self.upsample_forward_output_lost = None
        self.reset()

    @classmethod
    def from_reference(cls, module, geometry):
        """Install from an Upsample and its call-local forward geometry.

        ``geometry.forward.size_metadata`` stores mode, scale, pre- and post-resample
        strides in input pixels. Backward losses remain independently supplied.
        """
        if not isinstance(module, nn.Upsample):
            raise TypeError("Expected torch.nn.Upsample")
        if not all(hasattr(geometry, name) for name in ("forward", "backward_valid_lost", "upsample_backward_input_lost")):
            raise ValueError("Upsampling requires forward geometry and explicit reverse losses")
        forward = geometry.forward
        mode, scale, pre_stride, post_stride = forward.size_metadata
        reference_scale = module.scale_factor
        reference_scale = (reference_scale, reference_scale) if isinstance(reference_scale, (int, float)) else reference_scale
        if reference_scale is None or tuple(reference_scale) != tuple(scale) or module.size is not None:
            raise ValueError("Interpolation geometry scale must match the reference fixed scale")
        if mode != module.mode:
            raise ValueError("Interpolation geometry mode must match the reference")
        layer = cls._from_native_config(module)
        layer.scale_factor_hw = scale
        layer.pre_upsample_output_stride = torch.tensor((1, *pre_stride))
        layer.output_stride = torch.tensor((1, *post_stride))
        layer.post_upsample_output_stride = layer.output_stride
        layer.upsample_forward_output_lost = forward.output.lost
        layer.backward_valid_lost = geometry.backward_valid_lost
        layer.upsample_backward_input_lost = geometry.upsample_backward_input_lost if mode == "bilinear" else None
        layer._parameters = module._parameters.copy()
        layer._buffers = module._buffers.copy()
        layer._modules = module._modules.copy()
        layer._non_persistent_buffers_set = module._non_persistent_buffers_set.copy()
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                     "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
                     "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"):
            if hasattr(module, name):
                setattr(layer, name, getattr(module, name))
        layer._is_full_backward_hook = module._is_full_backward_hook
        layer.training = module.training
        # Bypass nn.Module registration: the held native layer is not a child.
        object.__setattr__(layer, "_reference_module", module)
        return layer

    def to_reference(self):
        """Restore the original native object and current interpolation settings."""
        module = getattr(self, "_reference_module", None)
        if module is None:
            module = self._native_from_config()
        for name in ("size", "scale_factor", "mode", "align_corners", "recompute_scale_factor"):
            setattr(module, name, getattr(self, name))
        module._parameters = self._parameters.copy()
        module._buffers = self._buffers.copy()
        module._modules = self._modules.copy()
        module._non_persistent_buffers_set = self._non_persistent_buffers_set.copy()
        for name in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                     "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                     "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
                     "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"):
            if hasattr(self, name):
                setattr(module, name, getattr(self, name))
        module._is_full_backward_hook = self._is_full_backward_hook
        module.training = self.training
        return module

    def begin_pass(self, plan, phase):
        """Reset traversal state at the beginning of each pass."""
        self.reset()

    def begin_tile(self, context):
        """Snapshot input-image coordinates for this tile's delayed backward."""
        box = context.input_box
        self.input_loc = Box(box.y, box.height, box.x, box.width, box.sides)
    def reset(self):
        self.seen_indices = Box(0, 0, 0, 0, None)
        self.input_loc = Box(0, 0, 0, 0, None)

    def forward(self, inpt: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "_reference_module") and self.input_loc.sides is None:
            raise RuntimeError("StreamingUpsample2d requires begin_tile with boundary sides before forward")
        return upsample2d(
            inpt,
            self.size,
            self.scale_factor,
            self.mode,
            self.align_corners,
            self.recompute_scale_factor,
            self.grad_lost,
            self.backward_valid_lost,
            self.upsample_backward_input_lost,
            self.seen_indices,
            self.pre_upsample_output_stride,
            self.output_stride,
            self.input_loc,
        )

    @classmethod
    def _from_native_config(cls, module: nn.Upsample) -> "StreamingUpsample2d":
        return cls(
            size=module.size,
            scale_factor=module.scale_factor,
            mode=module.mode,
            align_corners=module.align_corners,
            recompute_scale_factor=module.recompute_scale_factor,
        )

    def _native_from_config(self) -> nn.Upsample:
        return nn.Upsample(
            size=self.size,
            scale_factor=self.scale_factor,
            mode=self.mode,
            align_corners=self.align_corners,
            recompute_scale_factor=self.recompute_scale_factor,
        )
