"""Optional PyTorch Lightning integrations, loaded on demand."""
__all__ = ["LightningStreamingModule", "StreamingClassifier"]


def __getattr__(name):
    if name == "LightningStreamingModule":
        from .module import LightningStreamingModule
        return LightningStreamingModule
    if name == "StreamingClassifier":
        from .classification import StreamingClassifier
        return StreamingClassifier
    raise AttributeError(name)
