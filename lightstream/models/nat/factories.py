"""Named deterministic NCHW NAT streaming factories."""
from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.layers import NeighborhoodAttention2D
from . import nchw as models


def _prepare(builder, *, tile_size, pretrained, model_kwargs, options):
    def build():
        kwargs = dict(model_kwargs or {})
        invalid = [name for name in ("drop_rate", "attn_drop_rate", "drop_path_rate")
                   if kwargs.pop(name, 0)]
        if invalid:
            raise ValueError("Streaming NAT requires stochastic rates to be zero: " + ", ".join(invalid))
        return builder(pretrained=pretrained, **kwargs)

    options = dict(options)
    options["add_keep_modules"] = [NeighborhoodAttention2D, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)


def streaming_nat_nano(*, tile_size, pretrained=False, model_kwargs=None, **options) -> StreamingEngine:
    """Prepare NCHW NAT nano as a streaming feature extractor.

    See Also
    --------
    streaming_nat_tiny : Shared parameters and return value.
    """
    return _prepare(models.nchw_nat_nano, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_pico(*, tile_size, pretrained=False, model_kwargs=None, **options) -> StreamingEngine:
    """Prepare NCHW NAT pico as a streaming feature extractor.

    See Also
    --------
    streaming_nat_tiny : Shared parameters and return value.
    """
    return _prepare(models.nchw_nat_pico, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_mini(*, tile_size, pretrained=False, model_kwargs=None, **options) -> StreamingEngine:
    """Prepare NCHW NAT mini as a streaming feature extractor.

    See Also
    --------
    streaming_nat_tiny : Shared parameters and return value.
    """
    return _prepare(models.nchw_nat_mini, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_tiny(*, tile_size, pretrained=False, model_kwargs=None, **options) -> StreamingEngine:
    """Prepare NCHW NAT tiny as a streaming feature extractor.

    Parameters
    ----------
    tile_size : int
        Height and width of square RGB tiles.
    pretrained : bool, default=False
        Load the upstream pretrained weights.
    model_kwargs : dict, optional
        Arguments passed to the upstream model constructor.
        Stochastic drop rates must be zero for streaming.
    **options
        Cache and constructor options passed to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming feature extractor.
    """
    return _prepare(models.nchw_nat_tiny, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_small(*, tile_size, pretrained=False, model_kwargs=None, **options) -> StreamingEngine:
    """Prepare NCHW NAT small as a streaming feature extractor.

    See Also
    --------
    streaming_nat_tiny : Shared parameters and return value.
    """
    return _prepare(models.nchw_nat_small, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)


def streaming_nat_base(*, tile_size, pretrained=False, model_kwargs=None, **options) -> StreamingEngine:
    """Prepare NCHW NAT base as a streaming feature extractor.

    See Also
    --------
    streaming_nat_tiny : Shared parameters and return value.
    """
    return _prepare(models.nchw_nat_base, tile_size=tile_size, pretrained=pretrained,
                    model_kwargs=model_kwargs, options=options)
