"""Compatibility package for historical streaming engine imports."""

__all__ = ["StreamingEngine"]


def __getattr__(name):
    """Load the historical class only when a caller requests it."""
    if name == "StreamingEngine":
        from lightstream.core.engine import StreamingEngine
        return StreamingEngine
    raise AttributeError(name)
