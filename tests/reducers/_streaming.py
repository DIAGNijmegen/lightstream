"""Common installation for the original four-pixel reducer fixtures."""

from lightstream.core.engine.streaming_engine import StreamingEngine as StreamingCNN


def stream_head(model, *, batch):
    """Keep the original probe-based custom and batched reducer contracts."""
    return StreamingCNN(
        model, tile_shape=(batch, 3, 4, 4), deterministic=True,
        saliency=False, copy_to_gpu=False, statistics_on_cpu=False,
        normalize_on_gpu=False,
    )
