"""Named inceptionnext feature extractors.

Each factory accepts ``tile_size``, ``pretrained`` (default False), optional
``model_kwargs`` and options
forwarded to :func:`lightstream.prepare_streaming`. A family gamma callback
runs before geometry measurement and user callbacks are retained.
"""
from torch import nn
from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine
from . import model as models

def _set_layer_gamma(model, val=1.0):
    for module in model.modules():
        if getattr(module, "gamma", None) is not None:
            module.gamma.data.fill_(val)


def _prepare(builder, *, tile_size, pretrained, model_kwargs, options):
    def build():
        model = builder(pretrained=pretrained, **(model_kwargs or {}))
        backbone = nn.Sequential(model.stem, model.stages[:4])
        return backbone
    options = dict(options)
    callbacks = options.pop("before_streaming_init_callbacks", None) or []
    options["before_streaming_init_callbacks"] = [_set_layer_gamma, *callbacks]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_inceptionnext_atto(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare inceptionnext atto as a streaming feature extractor.

    See Also
    --------
    streaming_inceptionnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.inceptionnext_atto, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_inceptionnext_tiny(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare inceptionnext tiny as a streaming feature extractor.

    Parameters
    ----------
    tile_size : int
        Height and width of square RGB tiles.
    pretrained : bool, default=False
        Load the upstream pretrained weights.
    model_kwargs : dict, optional
        Arguments passed to the upstream model constructor.
    **options
        Cache and constructor options passed to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming feature extractor.
    """
    return _prepare(models.inceptionnext_tiny, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_inceptionnext_small(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare InceptionNeXt small as a streaming feature extractor.

    See Also
    --------
    streaming_inceptionnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.inceptionnext_small, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_inceptionnext_base(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare InceptionNeXt base as a streaming feature extractor.

    See Also
    --------
    streaming_inceptionnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.inceptionnext_base, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_inceptionnext_base_384(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare InceptionNeXt base_384 as a streaming feature extractor.

    See Also
    --------
    streaming_inceptionnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.inceptionnext_base_384, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)
