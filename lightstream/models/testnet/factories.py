"""Build the TestNet image classifier or its fully convolutional decoder."""

from collections.abc import Callable
from typing import Any

from torch import nn

from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine


def _prepare(
    build: Callable[[], nn.Module],
    tile_size: int,
    options: dict[str, Any],
) -> StreamingEngine:
    """Prepare a fresh TestNet with the caller's additional layer rules."""
    options = dict(options)
    options["add_keep_modules"] = [nn.BatchNorm2d, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_testnet(
    *,
    tile_size: int,
    **options: Any,
) -> StreamingEngine:
    """Prepare TestNet classification for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        One softmax-attention-pooled logit per image. The attention scores
        are detached during reduction.

    Notes
    -----
    The default registry lacks a Tanh rule. The gate requires a private
    pointwise registration and a stable module fingerprint.
    Default normalization divides raw RGB values by 255, using zero
    channel means and unit standard deviations.
    """
    from lightstream.models.testnet.testnet import testnet
    options.setdefault("mean", (0, 0, 0))
    options.setdefault("std", (1, 1, 1))
    return _prepare(testnet, tile_size, options)


def streaming_testnet_segment(
    *,
    tile_size: int,
    **options: Any,
) -> StreamingEngine:
    """Prepare TestNet segmentation for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        One dense logit channel. Choose height and width divisible by eight
        for the three pooling and upsampling stages.

    Notes
    -----
    Default normalization divides raw RGB values by 255, using zero
    channel means and unit standard deviations.
    """
    from lightstream.models.testnet.segment import testnet_segment
    options.setdefault("mean", (0, 0, 0))
    options.setdefault("std", (1, 1, 1))
    return _prepare(testnet_segment, tile_size, options)
