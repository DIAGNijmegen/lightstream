"""Probe metadata and coordinate streaming setup across distributed ranks."""
from __future__ import annotations

import io
import torch
from lightstream.core.engine import tile_cache as engine_cache
from lightstream.core.constructor import StreamingConstructor
from lightstream.core.engine.output_helpers import _flatten_output_structure
from lightstream.core.reducers import AdditiveReducer
from lightstream.core.layers import NeighborhoodAttention2D
from lightstream._tile_cache_store import TileCacheStore


def prepare(model, tile_size, cache_path, supplied_cache, constructor_options):
    """Prepare an engine, broadcasting geometry and collecting peer failures."""
    distributed = (torch.distributed.is_available() and torch.distributed.is_initialized()
                   and torch.distributed.get_world_size() > 1)
    if not distributed:
        engine, _ = _prepare_primary(
            model, tile_size, cache_path, supplied_cache, constructor_options)
        return engine

    rank = torch.distributed.get_rank()
    status = [None]
    engine = None
    if rank == 0:
        try:
            engine, required_names = _prepare_primary(
                model, tile_size, cache_path, supplied_cache, constructor_options)
            status[0] = {"ok": True, "cache": _cpu_cache(engine.get_tile_cache()),
                         "required_names": required_names}
        except Exception as exc:
            status[0] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    torch.distributed.broadcast_object_list(status, src=0)
    if not status[0]["ok"]:
        raise RuntimeError(f"Rank 0 failed while preparing tile cache: {status[0]['error']}")

    error = None
    if rank != 0:
        try:
            cache = status[0]["cache"]
            if not engine_cache.is_valid(cache, model, status[0]["required_names"]):
                raise ValueError("Invalid broadcast tile cache; peer cannot measure geometry")
            engine = _install(model, tile_size, cache, constructor_options, cache_only=True)
        except Exception as exc:
            error = f"Rank {rank}: {type(exc).__name__}: {exc}"
    failures = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(failures, error)
    failures = [failure for failure in failures if failure]
    if failures:
        raise RuntimeError("Streaming installation failed: " + "; ".join(failures))
    return engine


def _install(model, tile_size, cache, options, *, cache_only=False):
    constructor = StreamingConstructor(model, tile_size, tile_cache=cache,
                                       cache_only=cache_only, **options)
    return constructor.prepare_streaming_model()


def _prepare_primary(model, tile_size, cache_path, supplied_cache, options):
    """Probe, load or measure, and persist geometry on the primary rank only."""
    executed = set()
    metadata = build_metadata(model, tile_size, executed)
    store = TileCacheStore(cache_path, metadata) if cache_path is not None else None
    cache = store.load() if supplied_cache is None and store is not None else supplied_cache
    if cache is not None:
        try:
            compatible = (
                engine_cache.is_valid(cache, model, executed)
                and ("tile_cache_metadata" not in cache
                     or cache["tile_cache_metadata"] == metadata)
                and _flatten_spec(cache.get("output_spec", ("tensor", None)))
                    == metadata["flattened_public_output_spec"]
                and len(cache.get("output_stride_per_output", [cache["output_stride"]]))
                    == metadata["flattened_internal_output_count"]
            )
        except (TypeError, ValueError, KeyError, IndexError):
            compatible = False
        if not compatible:
            cache = None
    try:
        engine = _install(model, tile_size, cache, options)
    except Exception:
        if cache is None:
            raise
        # Constructor rollback restores the original model before a fresh probe.
        cache = None
        engine = _install(model, tile_size, None, options)
    if cache is None and supplied_cache is None and store is not None:
        store.save(engine.get_tile_cache())
    return engine, sorted(executed)


def build_metadata(model, tile_size, executed=None):
    """Probe output structure and record executed local layers on rank zero.

    Temporary hooks and model modes are restored after the forward probes.
    """
    reducers = [m for m in model.modules() if isinstance(m, AdditiveReducer)]
    metadata = {
        "version": 3,
        "geometry_fingerprint": _geometry_fingerprint(model),
        "model_class_name": model.__class__.__name__,
        "tile_shape": (1, 3, tile_size, tile_size),
        "flattened_public_output_spec": None,
        "flattened_internal_output_count": None,
        "reducer_class_names": [m.__class__.__name__ for m in reducers],
    }
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    dtype = parameter.dtype if parameter is not None else torch.get_default_dtype()
    modes = {m: m.training for m in model.modules()}
    passthrough = {m: getattr(m, "_streaming_passthrough", False) for m in reducers}
    handles = []
    if executed is not None:
        local_layers = (torch.nn.Conv2d, torch.nn.MaxPool2d, torch.nn.AvgPool2d,
                        torch.nn.Upsample, NeighborhoodAttention2D)
        for name, module in model.named_modules():
            if isinstance(module, local_layers):
                handles.append(module.register_forward_hook(
                    lambda module, inputs, output, name=name: executed.add(name)))
    try:
        model.eval()
        size = min(int(tile_size), 1024)
        tile = torch.ones((1, 3, size, size), dtype=dtype, device=device)
        with torch.no_grad():
            for m in reducers:
                m._streaming_passthrough = False
            _, spec = _flatten_output_structure(model(tile))
            for m in reducers:
                m._streaming_passthrough = True
            outputs, _ = _flatten_output_structure(model(tile))
        metadata["flattened_public_output_spec"] = _flatten_spec(spec)
        metadata["flattened_internal_output_count"] = len(outputs)
    finally:
        for handle in handles:
            handle.remove()
        for m, value in passthrough.items():
            m._streaming_passthrough = value
        for m, training in modes.items():
            m.training = training
    return metadata

def _flatten_spec(spec, path=""):
    kind, payload = spec
    if kind == "tensor":
        return [f"{path}:tensor"]
    if kind in {"tuple", "list"}:
        return [item for index, child in enumerate(payload)
                for item in _flatten_spec(child, f"{path}/{kind}[{index}]")]
    if kind == "dict":
        return [item for key, child in payload
                for item in _flatten_spec(child, f"{path}/dict[{key!r}]")]
    raise TypeError(f"Unsupported output spec kind: {kind}")

def _cpu_cache(cache):
    """Move nested serialized geometry to CPU before broadcasting to peers."""
    buffer = io.BytesIO()
    torch.save(cache, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=False)


def _geometry_fingerprint(model):
    """Record module structure and attributes that affect spatial geometry."""
    keys = ("in_channels", "out_channels", "groups", "kernel_size", "stride", "padding",
            "dilation", "ceil_mode", "count_include_pad", "divisor_override", "output_size",
            "scale_factor", "mode", "align_corners", "recompute_scale_factor", "num_heads",
            "head_dim", "window_size", "is_causal", "padding_mode")
    def freeze(value):
        if isinstance(value, (str, int, float, bool, type(None))):
            return value
        if isinstance(value, (tuple, list, torch.Size)):
            return tuple(freeze(v) for v in value)
        return repr(value)
    return tuple((name, f"{type(module).__module__}.{type(module).__qualname__}",
                  tuple((key, freeze(getattr(module, key))) for key in keys if hasattr(module, key)))
                 for name, module in model.named_modules())
