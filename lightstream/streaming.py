"""Direct preparation of a tiled streaming engine."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Callable

import torch
from torch import nn

from lightstream import _streaming_setup
from lightstream.core.analytical_geometry.analysis import analyze_geometry as analyze_geometry
from lightstream.core.engine.streaming_engine import StreamingEngine


def prepare_streaming(model_or_factory: nn.Module | Callable[[], nn.Module], *,
                      tile_size: int | tuple[int, int], tile_cache_path: str | Path | None = None,
                      tile_cache: dict | None = None, registry=None, **constructor_options) -> StreamingEngine:
    """Prepare a model for tiled forward and backward execution.

    Parameters
    ----------
    model_or_factory : torch.nn.Module or callable
        Backbone or zero-argument factory returning one. Distributed applications
        should call this after the process group is initialized.
    tile_size : int or tuple of int
        Square extent or (height, width) of a rectangular RGB tile.
    tile_cache_path : str or pathlib.Path, optional
        Persistent cache path. No disk cache is used when omitted.
    tile_cache : dict, optional
        In-memory analytical geometry; invalid geometry is recomputed unless
        ``cache_only`` is enabled. Retired measured caches are regenerated in
        normal mode and rejected in cache-only mode.
    registry : OperatorRegistry, optional
        Explicit geometry and streaming-layer registrations.
    **constructor_options
        Options forwarded to :class:`StreamingConstructor`.

    Notes
    -----
    BatchNorm requires tracked running statistics. Preparation freezes its
    running statistics and affine parameters until the engine is disabled,
    without freezing other normalization layers. Default initialized statistics
    are not pretrained statistics; load a checkpoint when those are needed.
    Running means must be finite and variances finite and nonnegative. Affine
    parameters shared with non-BatchNorm modules are unsupported. Stale
    BatchNorm gradients are cleared only on successful preparation. Buffer
    changes between a forward and its replay are rejected; move a prepared
    engine only when no image is awaiting replay.

    In a distributed job every rank must call this function after the process
    group is initialized. Factory construction failures are gathered and
    reported to every rank before geometry preparation begins.

    Returns
    -------
    StreamingEngine
        Prepared engine containing the converted backbone.
    """
    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )
    error = None
    model = None
    try:
        if tile_cache is not None and tile_cache_path is not None:
            raise ValueError("Pass either tile_cache or tile_cache_path, not both")
        cache_path = Path(tile_cache_path) if tile_cache_path is not None else None
        model = (model_or_factory if isinstance(model_or_factory, nn.Module)
                 else model_or_factory())
        if not isinstance(model, nn.Module):
            raise TypeError("The model factory must return a torch.nn.Module")
    except Exception as exc:
        error = exc
    if distributed:
        errors = [None] * torch.distributed.get_world_size()
        message = None
        if error is not None:
            rank = torch.distributed.get_rank()
            message = _streaming_setup._rank_error(rank, "construction", error)
        torch.distributed.all_gather_object(errors, message)
        if any(errors):
            failures = "; ".join(item for item in errors if item)
            raise RuntimeError("Streaming model construction failed: " + failures) from error
    elif error is not None:
        raise error
    engine = _streaming_setup.prepare(
        model, tile_size, cache_path, tile_cache, constructor_options, registry=registry)
    return engine
