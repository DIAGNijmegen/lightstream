"""Compose a streaming engine for a tiled model.

StreamingEngine owns setup, public cache access, and the lifetime of an image.
Preparation installs analytical bindings. Planning binds the actual image,
and state and lifecycle keep the traversal and callbacks alive across replay.
Tiled forward and backward share output assembly and optional input saliency.
Measured geometry, layer conversion, and tile cache helpers support direct
construction and legacy cache readers during the setup transition.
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
