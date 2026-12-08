"""Factories for the classification and segmentation TestNet models."""
from torch import nn
from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine


def _prepare(build, tile_size, options):
    options = dict(options)
    options["add_keep_modules"] = [nn.BatchNorm2d, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_testnet(*, tile_size, **options) -> StreamingEngine:
    """Prepare the classification TestNet for streaming.

    Parameters
    ----------
    tile_size : int
        Height and width of square RGB tiles.
    **options
        Cache and constructor options passed to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming model.
    """
    from lightstream.models.testnet.testnet import testnet
    options.setdefault("mean", (0, 0, 0))
    options.setdefault("std", (1, 1, 1))
    return _prepare(testnet, tile_size, options)


def streaming_testnet_segment(*, tile_size, **options) -> StreamingEngine:
    """Prepare the segmentation TestNet for streaming.

    Parameters
    ----------
    tile_size : int
        Height and width of square RGB tiles.
    **options
        Cache and constructor options passed to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming model.
    """
    from lightstream.models.testnet.segment import testnet_segment
    options.setdefault("mean", (0, 0, 0))
    options.setdefault("std", (1, 1, 1))
    return _prepare(testnet_segment, tile_size, options)
