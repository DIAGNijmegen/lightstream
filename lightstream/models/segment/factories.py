"""Factory for the WSS model."""
from torch import nn
from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine


def streaming_wss(*, encoder, tile_size, weights=None,
                  reducer_accumulator_dtype=None, **options) -> StreamingEngine:
    """Prepare the weakly supervised segmentation model for streaming.

    Parameters
    ----------
    encoder : str
        ResNet encoder name.
    tile_size : int
        Height and width of square RGB tiles.
    weights : optional
        Weights passed to the encoder constructor; defaults to no weights.
    reducer_accumulator_dtype : torch.dtype, optional
        Accumulation dtype used by the model's reducers.
    **options
        Cache and constructor options passed to ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Prepared streaming model.
    """
    def build():
        from lightstream.models.segment.model import WSS
        return WSS(encoder=encoder, weights=weights,
                   reducer_accumulator_dtype=reducer_accumulator_dtype)
    options = dict(options)
    options["add_keep_modules"] = [nn.BatchNorm2d, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)
