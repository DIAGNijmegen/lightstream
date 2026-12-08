"""Named convnext feature extractors.

Each factory accepts ``tile_size``, ``pretrained`` (default False), optional
``model_kwargs`` and options
forwarded to :func:`lightstream.prepare_streaming`. A family gamma callback
runs before geometry measurement and user callbacks are retained.
"""
from torch import nn
from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine
from timm.models import convnext as models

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


def streaming_convnext_atto(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext atto as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_atto, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_atto_ols(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext atto_ols as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_atto_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_femto(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext femto as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_femto, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_femto_ols(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext femto_ols as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_femto_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_pico(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext pico as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_pico, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_pico_ols(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext pico_ols as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_pico_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_nano(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext nano as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_nano, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_nano_ols(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext nano_ols as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_nano_ols, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_tiny_hnf(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext tiny_hnf as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_tiny_hnf, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_tiny(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext tiny as a streaming feature extractor.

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
    return _prepare(models.convnext_tiny, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_convnext_small(*, tile_size, pretrained=False, model_kwargs=None,
                             **options) -> StreamingEngine:
    """Prepare convnext small as a streaming feature extractor.

    See Also
    --------
    streaming_convnext_tiny : Shared parameters and return value.
    """
    return _prepare(models.convnext_small, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)
