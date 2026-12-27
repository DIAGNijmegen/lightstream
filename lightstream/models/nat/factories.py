"""Prepare deterministic NCHW neighborhood attention backbones for RGB images."""

from collections.abc import Callable
from typing import Any

from torch import nn

from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.layers import NeighborhoodAttention2D
from . import nchw as models


def _prepare(
    builder: Callable[..., nn.Module],
    *,
    tile_size: int,
    pretrained: bool,
    model_kwargs: dict[str, Any] | None,
    options: dict[str, Any],
) -> StreamingEngine:
    """Reject stochastic settings before building a local attention model."""

    def build() -> nn.Module:
        """Create a fresh native network for this preparation attempt."""
        kwargs = dict(model_kwargs or {})
        invalid = [name for name in ("drop_rate", "attn_drop_rate", "drop_path_rate")
                   if kwargs.pop(name, 0)]
        if invalid:
            raise ValueError("Streaming NAT requires stochastic rates to be zero: " + ", ".join(invalid))
        return builder(pretrained=pretrained, **kwargs)

    options = dict(options)
    options["add_keep_modules"] = [NeighborhoodAttention2D, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_nat_nano(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare NCHW NAT nano for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Keep False because this variant has no published checkpoint.
    model_kwargs : dict, optional
        Backend and compilation options. Keep stochastic rates at zero.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Last normalized NCHW stage at a stride of 32 input pixels.

    Notes
    -----
    Use deterministic evaluation with unit dilation and a supported CUDA
    attention backend. Select the backend explicitly for comparisons.
    """
    return _prepare(models.nchw_nat_nano, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_pico(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare NCHW NAT pico for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Keep False because this variant has no published checkpoint.
    model_kwargs : dict, optional
        Backend and compilation options. Keep stochastic rates at zero.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Last normalized NCHW stage at a stride of 32 input pixels.

    Notes
    -----
    Use deterministic evaluation with unit dilation and a supported CUDA
    attention backend. Select the backend explicitly for comparisons.
    """
    return _prepare(models.nchw_nat_pico, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_mini(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare NCHW NAT mini for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Backend and compilation options. Keep stochastic rates at zero.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Last normalized NCHW stage at a stride of 32 input pixels.

    Notes
    -----
    Use deterministic evaluation with unit dilation and a supported CUDA
    attention backend. Select the backend explicitly for comparisons.
    """
    return _prepare(models.nchw_nat_mini, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_tiny(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare NCHW NAT tiny for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Backend and compilation options. Keep stochastic rates at zero.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Last normalized NCHW stage at a stride of 32 input pixels.

    Notes
    -----
    Use deterministic evaluation with unit dilation and a supported CUDA
    attention backend. Select the backend explicitly for comparisons.
    """
    return _prepare(models.nchw_nat_tiny, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_small(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare NCHW NAT small for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Backend and compilation options. Keep stochastic rates at zero.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Last normalized NCHW stage at a stride of 32 input pixels.

    Notes
    -----
    Use deterministic evaluation with unit dilation and a supported CUDA
    attention backend. Select the backend explicitly for comparisons.
    """
    return _prepare(models.nchw_nat_small, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_base(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare NCHW NAT base for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Backend and compilation options. Keep stochastic rates at zero.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Last normalized NCHW stage at a stride of 32 input pixels.

    Notes
    -----
    Use deterministic evaluation with unit dilation and a supported CUDA
    attention backend. Select the backend explicitly for comparisons.
    """
    return _prepare(models.nchw_nat_base, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)
