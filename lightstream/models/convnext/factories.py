"""Extract spatial ConvNeXt features from the timm stem and four stages."""

from collections.abc import Callable
from typing import Any

from torch import nn

from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine
from timm.models import convnext as models


def _set_layer_gamma(model: nn.Module, val: float = 1.0) -> None:
    """Fill existing layer scales in place during the cold callback scope."""
    for module in model.modules():
        if getattr(module, "gamma", None) is not None:
            module.gamma.data.fill_(val)


def _prepare(
    builder: Callable[..., nn.Module],
    *,
    tile_size: int,
    pretrained: bool,
    model_kwargs: dict[str, Any] | None,
    options: dict[str, Any],
) -> StreamingEngine:
    """Build the stem and stages with the family callback first."""

    def build() -> nn.Module:
        """Create a fresh native network for this preparation attempt."""
        model = builder(pretrained=pretrained, **(model_kwargs or {}))
        backbone = nn.Sequential(model.stem, model.stages[:4])
        # Dropout masks cannot be replayed across tiles. Leave all other
        # module modes as supplied by the upstream builder.
        for module in backbone.modules():
            if isinstance(module, nn.Dropout):
                module.eval()
        return backbone

    options = dict(options)
    callbacks = options.pop("before_streaming_init_callbacks", None) or []
    options["before_streaming_init_callbacks"] = [_set_layer_gamma, *callbacks]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_convnext_atto(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt atto for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_atto, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_atto_ols(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt atto OLS for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_atto_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_femto(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt femto for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_femto, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_femto_ols(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt femto OLS for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_femto_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_pico(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt pico for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_pico, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_pico_ols(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt pico OLS for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_pico_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_nano(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt nano for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_nano, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_nano_ols(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt nano OLS for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_nano_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_tiny_hnf(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt tiny HNF for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_tiny_hnf, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_tiny(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt tiny for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_tiny, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_small(
    *,
    tile_size: int,
    pretrained: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare ConvNeXt small for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    pretrained : bool, default=False
        Request upstream weights. A missing local copy can require a download.
    model_kwargs : dict, optional
        Arguments forwarded to the upstream model builder.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features after the stem and up to four stages, before pooling.

    Notes
    -----
    During plan generation the family callback sets gamma to one before
    user callbacks. Setup restores the original values before installation.
    A compatible cache hit skips both callback lists. Verify the resolved
    graph and use fixed evaluation statistics.
    """
    return _prepare(models.convnext_small, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)
