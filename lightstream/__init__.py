"""Top-level Lightstream package exports."""

from __future__ import annotations

__all__ = ["prepare_streaming", "LightningStreamingModule", "StreamingClassifier"]


def __getattr__(name: str):
    if name == "prepare_streaming":
        from .streaming import prepare_streaming
        return prepare_streaming
    if name == "StreamingClassifier":
        from .pl.classification import StreamingClassifier
        return StreamingClassifier
    if name == "LightningStreamingModule":
        from .pl.module import LightningStreamingModule

        return LightningStreamingModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
