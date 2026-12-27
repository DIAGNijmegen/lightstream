"""Expose the spatial torchvision ResNet stages without pooling or classification."""

from collections.abc import Callable
from typing import Any

from torch import nn
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    resnet18, resnet34, resnet50,
)

from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine


def split_resnet(net: nn.Module) -> nn.Sequential:
    """Reuse the stem and four residual stages of a torchvision ResNet.

    Parameters
    ----------
    net : torch.nn.Module
        ResNet with registered stem, pooling and residual stages. Switch to
        evaluation mode before preparing a backbone with fixed BatchNorm.

    Returns
    -------
    torch.nn.Sequential
        Shared modules ending at layer4. Mode changes and parameter updates
        on these stages also affect the original classifier.
    """
    layers = [net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4]
    return nn.Sequential(*layers)


def _prepare_resnet(
    builder: Callable[..., nn.Module],
    *,
    tile_size: int,
    weights: ResNet18_Weights | ResNet34_Weights | ResNet50_Weights | None,
    progress: bool,
    model_kwargs: dict[str, Any] | None,
    options: dict[str, Any],
) -> StreamingEngine:
    """Bind the matching torchvision builder and retain BatchNorm modules."""

    def build() -> nn.Module:
        """Create a fresh native network for this preparation attempt."""
        model = builder(weights=weights, progress=progress, **(model_kwargs or {}))
        return split_resnet(model)

    options = dict(options)
    options["add_keep_modules"] = [nn.BatchNorm2d, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_resnet18(
    *,
    tile_size: int,
    weights: ResNet18_Weights | None = None,
    progress: bool = True,
    model_kwargs: dict | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare torchvision ResNet-18 for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    weights : ResNet18_Weights, optional
        Matching torchvision checkpoint. None keeps random initialization.
    progress : bool, default=True
        Show progress when downloading a requested checkpoint.
    model_kwargs : dict, optional
        Extra torchvision arguments. Stride and dilation affect tile geometry.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features through layer4 at nominal stride 32. The standard
        model exposes 512 channels before global pooling.

    Notes
    -----
    Analytical setup requires fixed evaluation-mode BatchNorm statistics.
    The default builder creates training-mode BatchNorm. For explicit mode
    control, prepare an evaluated backbone returned by split_resnet.
    """
    return _prepare_resnet(resnet18, tile_size=tile_size, weights=weights, progress=progress,
                           model_kwargs=model_kwargs, options=options)


def streaming_resnet34(
    *,
    tile_size: int,
    weights: ResNet34_Weights | None = None,
    progress: bool = True,
    model_kwargs: dict | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare torchvision ResNet-34 for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    weights : ResNet34_Weights, optional
        Matching torchvision checkpoint. None keeps random initialization.
    progress : bool, default=True
        Show progress when downloading a requested checkpoint.
    model_kwargs : dict, optional
        Extra torchvision arguments. Stride and dilation affect tile geometry.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features through layer4 at nominal stride 32. The standard
        model exposes 512 channels before global pooling.

    Notes
    -----
    Analytical setup requires fixed evaluation-mode BatchNorm statistics.
    The default builder creates training-mode BatchNorm. For explicit mode
    control, prepare an evaluated backbone returned by split_resnet.
    """
    return _prepare_resnet(resnet34, tile_size=tile_size, weights=weights, progress=progress,
                           model_kwargs=model_kwargs, options=options)


def streaming_resnet50(
    *,
    tile_size: int,
    weights: ResNet50_Weights | None = None,
    progress: bool = True,
    model_kwargs: dict | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare torchvision ResNet-50 for tiled RGB images.

    Parameters
    ----------
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    weights : ResNet50_Weights, optional
        Matching torchvision checkpoint. None keeps random initialization.
    progress : bool, default=True
        Show progress when downloading a requested checkpoint.
    model_kwargs : dict, optional
        Extra torchvision arguments. Stride and dilation affect tile geometry.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Spatial features through layer4 at nominal stride 32. The standard
        model exposes 2048 channels before global pooling.

    Notes
    -----
    Analytical setup requires fixed evaluation-mode BatchNorm statistics.
    The default builder creates training-mode BatchNorm. For explicit mode
    control, prepare an evaluated backbone returned by split_resnet.
    """
    return _prepare_resnet(resnet50, tile_size=tile_size, weights=weights, progress=progress,
                           model_kwargs=model_kwargs, options=options)
