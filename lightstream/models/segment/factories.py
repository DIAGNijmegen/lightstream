"""Prepare four attention-pooled image scores for weakly supervised segmentation."""

from typing import Any

from torch import dtype, nn

from lightstream.streaming import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine


def streaming_wss(
    *,
    encoder: str,
    tile_size: int,
    weights: str | None = None,
    reducer_accumulator_dtype: dtype | None = None,
    **options: Any,
) -> StreamingEngine:
    """Prepare weakly supervised segmentation for tiled RGB images.

    Parameters
    ----------
    encoder : str
        Use resnet18 or resnet34 for the fixed-width decoder.
    tile_size : int
        Side length of a square input tile in pixels, including overlap.
    weights : str, optional
        Use None for random initialization or "default" for torchvision weights.
    reducer_accumulator_dtype : torch.dtype, optional
        Use float32 or float64 for per-tile and image statistics. None
        follows input precision with a minimum of float32.
    **options : Any
        Normalization, registry and cache options for ``prepare_streaming``.

    Returns
    -------
    StreamingEngine
        Four pooled scores in decoder order, ending with the fused score.
        Each reducer resizes the mask and detaches its attention weights.

    Notes
    -----
    The factory uses the encoder's default BatchNorm mode. Analytical
    preparation requires fixed running statistics. Prepare an evaluated
    native model directly to set the mode before validation.
    """

    def build() -> nn.Module:
        """Create a fresh native network for this preparation attempt."""
        from lightstream.models.segment.model import WSS
        return WSS(encoder=encoder, weights=weights,
                   reducer_accumulator_dtype=reducer_accumulator_dtype)

    options = dict(options)
    options["add_keep_modules"] = [nn.BatchNorm2d, *(options.pop("add_keep_modules", None) or [])]
    return prepare_streaming(build, tile_size=tile_size, **options)
