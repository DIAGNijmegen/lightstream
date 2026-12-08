"""Neighborhood Attention Transformer models and NCHW building blocks."""

from lightstream.models.nat.nchw import (
    ConvDownsampler,
    NCHWConvTokenizer,
    NCHWNAT,
    NCHWNATBlock,
    NCHWNATLayer,
    PointwiseConvMlp,
    nchw_nat_base,
    nchw_nat_mini,
    nchw_nat_nano,
    nchw_nat_pico,
    nchw_nat_small,
    nchw_nat_tiny,
)

__all__ = [
    "ConvDownsampler",
    "NCHWConvTokenizer",
    "NCHWNAT",
    "NCHWNATBlock",
    "NCHWNATLayer",
    "PointwiseConvMlp",
    "nchw_nat_base",
    "nchw_nat_mini",
    "nchw_nat_nano",
    "nchw_nat_pico",
    "nchw_nat_small",
    "nchw_nat_tiny",
    "nat_nano",
    "nat_pico",
    "nat_mini",
    "nat_tiny",
    "nat_small",
    "nat_base",
]


from .factories import (
    streaming_nat_nano,
    streaming_nat_pico,
    streaming_nat_mini,
    streaming_nat_tiny,
    streaming_nat_small,
    streaming_nat_base,
)

__all__ += [
    "streaming_nat_nano",
    "streaming_nat_pico",
    "streaming_nat_mini",
    "streaming_nat_tiny",
    "streaming_nat_small",
    "streaming_nat_base",
]


def __getattr__(name):
    """Import the optional NATTEN-dependent NHWC reference only on demand."""
    if name in {"nat_base", "nat_mini", "nat_nano", "nat_pico", "nat_small", "nat_tiny"}:
        from importlib import import_module
        return getattr(import_module("lightstream.models.nat.nat"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
