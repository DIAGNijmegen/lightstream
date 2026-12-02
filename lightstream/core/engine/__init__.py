"""Tiled streaming engine."""

__all__ = ["StreamingEngine"]


def __getattr__(name):
    if name == "StreamingEngine":
        from .streaming_engine import StreamingEngine
        return StreamingEngine
    raise AttributeError(name)
