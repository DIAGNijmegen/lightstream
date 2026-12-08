"""Lazy public model factory exports."""
from importlib import import_module

__all__ = [
    "streaming_wss",
    "streaming_sshr",
    "streaming_testnet",
    "streaming_testnet_segment",
    "streaming_resnet18",
    "streaming_resnet34",
    "streaming_resnet50",
    "streaming_convnext_atto",
    "streaming_convnext_atto_ols",
    "streaming_convnext_femto",
    "streaming_convnext_femto_ols",
    "streaming_convnext_pico",
    "streaming_convnext_pico_ols",
    "streaming_convnext_nano",
    "streaming_convnext_nano_ols",
    "streaming_convnext_tiny_hnf",
    "streaming_convnext_tiny",
    "streaming_convnext_small",
    "streaming_inceptionnext_atto",
    "streaming_inceptionnext_tiny",
    "streaming_nat_nano",
    "streaming_nat_pico",
    "streaming_nat_mini",
    "streaming_nat_tiny",
    "streaming_nat_small",
    "streaming_nat_base",
    "streaming_inceptionnext_small",
    "streaming_inceptionnext_base",
    "streaming_inceptionnext_base_384",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "streaming_wss":
        family = "segment"
    elif name == "streaming_sshr":
        family = "sshr"
    elif name.startswith("streaming_testnet"):
        family = "testnet"
    elif name.startswith("streaming_resnet"):
        family = "resnet"
    elif name.startswith("streaming_convnext_"):
        family = "convnext"
    elif name.startswith("streaming_inceptionnext_"):
        family = "inceptionnext"
    else:
        family = "nat"
    return getattr(import_module(f".{family}", __name__), name)
