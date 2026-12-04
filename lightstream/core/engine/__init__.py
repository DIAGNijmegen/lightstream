"""Configure and run a tiled streaming model.

Start at streaming_engine for the public entry point. Follow
model_configuration and layer_conversion for measurement setup, layer
replacement, and rollback. Read model_tile_geometry, tile_geometry_measurement,
and tile_cache for the measured model contract and its cache.

Read image_tile_plan for input-space traversal and tiled_forward_state for
per-image state. tiled_forward and tiled_backward execute the paired
traversals. model_outputs and output_helpers handle structured heads,
mask domains, and stitching, while input_saliency accumulates optional
input gradients during replay.
"""

__all__ = ["StreamingEngine"]


def __getattr__(name):
    """Resolve the streaming engine class when the package export is requested.

    Parameters
    ----------
    name : str
        Package attribute name.

    Returns
    -------
    type
        The StreamingEngine class for the supported lazy export.

    Raises
    ------
    AttributeError
        If this package does not provide the requested attribute.
    """
    if name == "StreamingEngine":
        from .streaming_engine import StreamingEngine
        return StreamingEngine
    raise AttributeError(name)
