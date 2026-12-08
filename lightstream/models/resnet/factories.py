"""Named ResNet factories returning prepared streaming engines."""
from torch import nn
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    resnet18, resnet34, resnet50,
)

from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine

def split_resnet(net):
    """Return the convolutional feature extractor from a torchvision ResNet."""
    layers = [net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4]
    return nn.Sequential(*layers)


def _prepare_resnet(builder, *, tile_size, weights, progress, model_kwargs, options):
    def build():
        model = builder(weights=weights, progress=progress, **(model_kwargs or {}))
        return split_resnet(model)
    options = dict(options)
    options["add_keep_modules"] = [nn.BatchNorm2d, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_resnet18(*, tile_size: int, weights: ResNet18_Weights | None = None,
                       progress: bool = True, model_kwargs: dict | None = None,
                       **options) -> StreamingEngine:
    """Prepare torchvision ResNet-18 as a streaming feature extractor.

    Parameters
    ----------
    tile_size : int
        Height and width of square input tiles.
    weights : ResNet18_Weights, optional
        Torchvision pretrained weights. Defaults to no pretrained weights.
    progress : bool, default=True
        Show download progress when weights are requested.
    model_kwargs : dict, optional
        Additional arguments for the torchvision constructor.
    **options
        Cache and constructor options forwarded to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming feature extractor.
    """
    return _prepare_resnet(resnet18, tile_size=tile_size, weights=weights, progress=progress,
                           model_kwargs=model_kwargs, options=options)


def streaming_resnet34(*, tile_size: int, weights: ResNet34_Weights | None = None,
                       progress: bool = True, model_kwargs: dict | None = None,
                       **options) -> StreamingEngine:
    """Prepare torchvision ResNet-34 as a streaming feature extractor.

    Parameters
    ----------
    tile_size : int
        Height and width of square input tiles.
    weights : ResNet34_Weights, optional
        Torchvision pretrained weights. Defaults to no pretrained weights.
    progress : bool, default=True
        Show download progress when weights are requested.
    model_kwargs : dict, optional
        Additional arguments for the torchvision constructor.
    **options
        Cache and constructor options forwarded to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming feature extractor.
    """
    return _prepare_resnet(resnet34, tile_size=tile_size, weights=weights, progress=progress,
                           model_kwargs=model_kwargs, options=options)


def streaming_resnet50(*, tile_size: int, weights: ResNet50_Weights | None = None,
                       progress: bool = True, model_kwargs: dict | None = None,
                       **options) -> StreamingEngine:
    """Prepare torchvision ResNet-50 as a streaming feature extractor.

    Parameters
    ----------
    tile_size : int
        Height and width of square input tiles.
    weights : ResNet50_Weights, optional
        Torchvision pretrained weights. Defaults to no pretrained weights.
    progress : bool, default=True
        Show download progress when weights are requested.
    model_kwargs : dict, optional
        Additional arguments for the torchvision constructor.
    **options
        Cache and constructor options forwarded to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming feature extractor.
    """
    return _prepare_resnet(resnet50, tile_size=tile_size, weights=weights, progress=progress,
                           model_kwargs=model_kwargs, options=options)
