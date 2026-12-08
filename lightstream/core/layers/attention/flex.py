"""NHWC neighborhood attention implemented with PyTorch FlexAttention."""
from functools import lru_cache

import torch
from torch import nn


def _pair(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("expected a scalar or pair")
        return tuple(value)
    return (value, value)


_compiled_mask_builder = None


def _mask_builder(device):
    """Compile CUDA mask construction once, outside the attention graph."""
    from torch.nn.attention.flex_attention import create_block_mask

    global _compiled_mask_builder
    if device.type != "cuda":
        return create_block_mask
    if _compiled_mask_builder is None:
        _compiled_mask_builder = torch.compile(create_block_mask)
    return _compiled_mask_builder


@lru_cache(maxsize=32)
def _block_mask(height, width, kernel, device):
    """Cache shape-only masks; no input tensors are retained."""
    length = height * width
    def mask_mod(_batch, _head, query, key):
        qy, qx = query // width, query % width
        ky, kx = key // width, key % width
        sy = torch.clamp(qy - kernel // 2, min=0, max=height - kernel)
        sx = torch.clamp(qx - kernel // 2, min=0, max=width - kernel)
        return ((query < length) & (key < length) & (ky >= sy) &
                (ky < sy + kernel) & (kx >= sx) & (kx < sx + kernel))

    return _mask_builder(device)(mask_mod, B=None, H=None, Q_LEN=length,
                                 KV_LEN=length, device=device, BLOCK_SIZE=64)


class FlexNeighborhoodAttention2D(nn.Module):
    """NATTEN-compatible parameters and shifted, square neighborhood windows."""
    def __init__(self, dim, num_heads, kernel_size=7, dilation=None,
                 rel_pos_bias=False, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0., attention_compile="auto"):
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.dilation = _pair(1 if dilation is None else dilation)
        k = self.kernel_size[0]
        if k <= 0 or k % 2 == 0 or self.kernel_size != (k, k):
            raise ValueError("Flex attention requires an odd square kernel")
        if self.dilation != (1, 1):
            raise ValueError("Flex attention supports dilation=1")
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if attn_drop:
            raise ValueError("Flex attention does not support attention dropout")
        if attention_compile not in {"auto", "eager", "kernel", "module"}:
            raise ValueError("attention_compile must be auto, eager, kernel, or module")
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale if qk_scale is not None else self.head_dim ** -0.5
        self.attn_drop_rate = attn_drop
        self.attention_compile = attention_compile
        self.effective_compile_mode = "eager"
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rpb = nn.Parameter(torch.zeros(num_heads, 2 * k - 1, 2 * k - 1)) if rel_pos_bias else None
        if self.rpb is not None:
            nn.init.trunc_normal_(self.rpb, std=0.02)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self._compiled_module = None
        self._compiled_kernel = None

    def __getstate__(self):
        """Discard bound compiled callables when copying or serializing a module."""
        state = super().__getstate__()
        state["_compiled_module"] = None
        state["_compiled_kernel"] = None
        return state

    def forward(self, x):
        """Build the spatial mask before invoking the selected compilation scope."""
        if x.ndim != 4:
            raise ValueError("Flex attention expects NHWC rank-4 input")
        _, height, width, channels = x.shape
        if channels != self.dim or min(height, width) < self.kernel_size[0]:
            raise ValueError("input channels must match dim and spatial dimensions must fit the kernel")
        mask = _block_mask(height, width, self.kernel_size[0], x.device)
        mode = self.attention_compile
        if mode == "auto":
            mode = "module" if x.is_cuda and x.dtype != torch.float64 else "eager"
        self.effective_compile_mode = mode
        if mode == "module":
            if self._compiled_module is None:
                self._compiled_module = torch.compile(self._module_forward, fullgraph=True)
            return self._compiled_module(x, mask, False)
        if mode == "kernel" and self._compiled_kernel is None:
            from torch.nn.attention.flex_attention import flex_attention
            self._compiled_kernel = torch.compile(flex_attention, fullgraph=True)
        return self._module_forward(x, mask, mode == "kernel")

    def _module_forward(self, x, mask, compiled_kernel):
        """Project QKV, apply attention and project the output."""
        from torch.nn.attention.flex_attention import flex_attention
        batch, height, width, channels = x.shape
        qkv = self.qkv(x).reshape(batch, height, width, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        def flatten(tensor):
            return tensor.permute(0, 3, 1, 2, 4).reshape(batch, self.num_heads, height * width, self.head_dim)
        q, k, v = flatten(q) * self.scale, flatten(k), flatten(v)
        rpb = self.rpb
        kernel = self.kernel_size[0]
        def score_mod(score, _batch, head, query, key):
            qy, qx = query // width, query % width
            ky, kx = key // width, key % width
            iy = torch.clamp(ky - qy + kernel - 1, 0, 2 * kernel - 2)
            ix = torch.clamp(kx - qx + kernel - 1, 0, 2 * kernel - 2)
            return score + rpb[head, iy, ix]
        operator = self._compiled_kernel if compiled_kernel else flex_attention
        output = operator(q, k, v, score_mod=score_mod if rpb is not None else None,
                          block_mask=mask, scale=1.0,
                          kernel_options={"BACKEND": "TRITON"})
        output = output.transpose(1, 2).reshape(batch, height, width, channels)
        return self.proj_drop(self.proj(output))
