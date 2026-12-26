"""Probe metadata and coordinate streaming setup across distributed ranks."""
from __future__ import annotations

import io
import torch
from lightstream.core.engine import tile_cache as engine_cache
from lightstream.core.constructor import StreamingConstructor
from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.reducers import AdditiveReducer
from lightstream.core.layers import NeighborhoodAttention2D
from lightstream._tile_cache_store import TileCacheStore


def _rank_error(rank, phase, error):
    """Describe a rank failure without allowing a broken __str__ to hang peers."""
    try:
        detail = str(error)
    except BaseException:
        detail = "<message unavailable>"
    return f"Rank {rank} {phase}: {type(error).__name__}: {detail[:512]}"


def prepare(model, tile_size, cache_path, supplied_cache, constructor_options, *, registry=None):
    """Prepare analytically, coordinating installation and publication across ranks."""
    distributed = (torch.distributed.is_available() and torch.distributed.is_initialized()
                   and torch.distributed.get_world_size() > 1)
    if not distributed:
        return _prepare_analytical(model, tile_size, cache_path, supplied_cache,
                                   registry=registry, constructor_options=constructor_options)
    rank = torch.distributed.get_rank()
    # Compare caller intent before rank zero reads, generates or installs.
    # Supplied payloads are normalized as primitive data before coordination.
    descriptor = None
    preflight_error = None
    try:
        import json
        from hashlib import sha256
        from lightstream._tile_cache_store import _encode_data
        from pathlib import Path

        strict = constructor_options.get("cache_only", False)
        if type(strict) is not bool:
            raise ValueError("cache_only must be a bool")
        if type(tile_size) is not int or tile_size <= 0:
            raise ValueError("tile_size must be a positive integer")
        if cache_path is not None and supplied_cache is not None:
            raise ValueError("Pass either tile_cache or tile_cache_path, not both")
        source = "path" if cache_path is not None else ("supplied" if supplied_cache is not None else "missing")
        path = str(Path(cache_path).absolute()) if cache_path is not None else None
        if (type(supplied_cache) is dict and
                type(supplied_cache.get("engine_cache_version")) is int):
            if strict:
                raise ValueError("retired measured cache is invalid in cache-only mode")
            supplied = "retired-measured-schema"
        elif supplied_cache is not None:
            try:
                encoded = json.dumps(_encode_data(supplied_cache), ensure_ascii=True,
                                     allow_nan=False, separators=(",", ":"))
            except (ValueError, TypeError, OverflowError, RecursionError):
                if strict:
                    raise ValueError("invalid supplied cache in cache-only mode") from None
                supplied = "invalid-supplied-cache"
            else:
                supplied = "analytical:" + sha256(encoded.encode("ascii")).hexdigest()
        else:
            supplied = None
        descriptor = (strict, source, tile_size, path, supplied)
    except Exception as error:
        preflight_error = _rank_error(rank, "cache preflight", error)
    records = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(records, (descriptor, preflight_error))
    errors = [item[1] for item in records if item[1]]
    if errors:
        raise RuntimeError("Analytical preparation failed: " + "; ".join(errors))
    mismatches = [index for index, item in enumerate(records) if item[0] != records[0][0]]
    if mismatches:
        raise RuntimeError(f"Analytical preparation failed: cache policy/source/tile/path or supplied plan differs on ranks {mismatches}")
    entry = None
    capture_failure = None
    try:
        callbacks = (constructor_options.get("before_streaming_init_callbacks") or
                     constructor_options.get("after_streaming_init_callbacks"))
        if rank == 0 and callbacks:
            entry = (True, _capture_callback_state(model))
        else:
            from lightstream.core.engine.preparation import _paths, _snapshot
            entry = (False, _snapshot(_paths(model)))
    except Exception as error:
        capture_failure = _rank_error(rank, "snapshot", error)
    capture_failures = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(capture_failures, capture_failure)
    if any(capture_failures):
        raise RuntimeError("Analytical preparation failed: " + "; ".join(
            item for item in capture_failures if item))
    engine = None
    message = [None]
    if rank == 0:
        try:
            engine = _prepare_analytical(model, tile_size, cache_path, supplied_cache,
                                        registry=registry, constructor_options=constructor_options,
                                        _defer_publish=True,
                                        _callback_state=entry[1] if entry[0] else None)
            message[0] = {"cache": engine.analytical_cache}
        except Exception as error:
            message[0] = {"error": _rank_error(rank, "preparation", error)}
    torch.distributed.broadcast_object_list(message, src=0)
    failure = None
    if "error" in message[0]:
        failure = message[0]["error"]
    elif rank != 0:
        try:
            peer_options = dict(constructor_options)
            peer_options.pop("cache_only", None)
            engine = _prepare_analytical(model, tile_size, supplied_cache=message[0]["cache"],
                                         registry=registry, cache_only=True,
                                         constructor_options=peer_options)
        except Exception as error:
            failure = _rank_error(rank, "preparation", error)
    failures = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(failures, failure)
    if not any(failures) and rank == 0 and cache_path is not None and engine._analytical_cache_generated:
        try:
            TileCacheStore(cache_path, {}).save_analytical(engine.analytical_cache)
        except Exception as error:
            failure = _rank_error(rank, "publication", error)
    else:
        failure = None
    publication = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(publication, failure)
    failures = [item for item in failures + publication if item]
    if failures:
        rollback_messages = []
        try:
            if engine is not None:
                engine.restore_analytical()
        except Exception as error:
            rollback_messages.append(_rank_error(rank, "installation rollback", error))
        try:
            if entry[0]:
                _restore_callback_state(entry[1])
            else:
                from lightstream.core.engine.preparation import _recover
                _recover(entry[1])
        except Exception as error:
            rollback_messages.append(_rank_error(rank, "state rollback", error))
        rollback = "; ".join(rollback_messages) if rollback_messages else None
        rollback_errors = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(rollback_errors, rollback)
        raise RuntimeError("Analytical preparation failed: " + "; ".join(
            failures + [item for item in rollback_errors if item]))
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


def _capture_callback_state(model):
    """Retain registration and tensor storage identities across callbacks."""
    from lightstream.core.engine.preparation import _paths, _snapshot

    snapshots = _snapshot(_paths(model))
    tensors = []
    seen = set()
    for module in model.modules():
        for value in (*module._parameters.values(), *module._buffers.values()):
            if value is not None and id(value) not in seen:
                seen.add(id(value))
                tensors.append((value, value.data, value.detach().clone(), value.requires_grad))
    gradients = []
    for parameter in model.parameters():
        gradient = parameter.grad
        gradients.append((parameter, gradient, None if gradient is None else gradient.data,
                          None if gradient is None else gradient.detach().clone()))
    return snapshots, tensors, gradients


def _restore_callback_state(state):
    """Restore original registrations, storage views, values and gradient aliases."""
    from lightstream.core.engine.preparation import _recover

    snapshots, tensors, gradients = state
    _recover(snapshots)
    with torch.no_grad():
        for value, storage, saved, requires_grad in tensors:
            value.data = storage
            value.copy_(saved)
            value.requires_grad_(requires_grad)
        for parameter, reference, storage, saved in gradients:
            if reference is not None:
                reference.data = storage
                reference.copy_(saved)
            parameter.grad = reference


def _restore_with_note(state, error):
    try:
        _restore_callback_state(state)
    except BaseException as restore_error:
        if hasattr(error, "add_note"):
            error.add_note(f"Preparation state restoration failed: {restore_error}")


def _prepare_analytical(model, tile_size, cache_path=None, supplied_cache=None, *,
                        registry=None, cache_only=False, constructor_options=None, _defer_publish=False,
                        _callback_state=None):
    """Prepare through symbolic geometry without invoking tensor forwards.

    This inactive route is single-rank; public and distributed activation is
    owned by the subsequent integration. Managed disk publication occurs only
    after installation and callbacks succeed.
    """
    from lightstream.core.analytical_geometry.binding import bind_calls
    from lightstream.core.analytical_geometry.cache import decode_analytical_cache, encode_analytical_cache
    from lightstream.core.analytical_geometry.cache_fingerprint import analytical_fingerprint
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import production_registry
    from lightstream.core.engine.streaming_engine import StreamingEngine

    if supplied_cache is not None and cache_path is not None:
        raise ValueError("Pass either tile_cache or tile_cache_path, not both")
    if type(tile_size) is not int or tile_size <= 0:
        raise ValueError("tile_size must be a positive integer")
    registry = production_registry() if registry is None else registry
    options = dict(constructor_options or {})
    keep = options.pop("add_keep_modules", ()) or ()
    if keep:
        registry = registry.copy()
        for target in keep:
            if not isinstance(target, type) or not issubclass(target, torch.nn.Module):
                raise TypeError("add_keep_modules entries must be module types")
            rule = registry.resolve_module(target)
            if rule is None:
                raise ValueError(f"{target.__module__}.{target.__qualname__}: register geometry in the registry before using add_keep_modules")
            registry._insert("module", (target,), rule.geometry, leaf=True,
                             include_subclasses=rule.include_subclasses,
                             streaming_layer=rule.streaming_layer, replace=True)
    cache_only = options.pop("cache_only", cache_only)
    if type(cache_only) is not bool:
        raise ValueError("cache_only must be a bool")
    before = tuple(options.pop("before_streaming_init_callbacks", ()) or ())
    after = tuple(options.pop("after_streaming_init_callbacks", ()) or ())
    allowed = {"verbose", "deterministic", "saliency", "diagnose_saliency_assembly",
               "copy_to_gpu", "statistics_on_cpu", "normalize_on_gpu", "mean", "std"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported analytical constructor options: {sorted(unknown)}")
    defaults = {"verbose": True, "deterministic": False, "saliency": False,
                "diagnose_saliency_assembly": False, "copy_to_gpu": False,
                "statistics_on_cpu": True, "normalize_on_gpu": True,
                "mean": None, "std": None}
    defaults.update(options)
    if not defaults["statistics_on_cpu"]:
        tensors = tuple(model.parameters()) + tuple(model.buffers())
        if not tensors or any(value.device.type != "cuda" for value in tensors):
            raise ValueError("statistics_on_cpu=False requires a CUDA-placed model; move it to CUDA before preparation")
    tile = (tile_size, tile_size)
    trace = trace_calls(model, registry)
    calls = bind_calls(trace)
    store = TileCacheStore(cache_path, {}) if cache_path is not None else None
    cache = store.load_analytical() if store is not None else supplied_cache
    bound = None
    if cache is not None:
        try:
            bound = decode_analytical_cache(cache, trace, calls, tile, 3)
        except ValueError:
            if cache_only:
                raise
    elif cache_only:
        raise ValueError("analytical cache required in cache-only mode")

    engine = None
    generated = bound is None
    if bound is None:
        state = (_callback_state if _callback_state is not None else _capture_callback_state(model)) if before or after else None
        try:
            for callback in before:
                callback(model)
            if before:
                prepared_trace = trace_calls(model, registry)
                prepared_calls = bind_calls(prepared_trace)
            else:
                prepared_trace, prepared_calls = trace, calls
            cache = encode_analytical_cache(prepared_trace, prepared_calls, tile, 3)
            prepared_key = analytical_fingerprint(prepared_trace, prepared_calls, tile, 3)
        except BaseException as error:
            if state is not None:
                _restore_with_note(state, error)
            raise
        if before:
            _restore_callback_state(state)
        restored_trace = trace_calls(model, registry) if before else trace
        restored_calls = bind_calls(restored_trace) if before else calls
        if analytical_fingerprint(restored_trace, restored_calls, tile, 3) != prepared_key:
            raise ValueError("preparation callbacks changed the analytical graph or configuration")
        trace, calls = restored_trace, restored_calls
        bound = decode_analytical_cache(cache, trace, calls, tile, 3)
        try:
            for callback in after:
                callback(model)
            if after:
                checked_trace = trace_calls(model, registry)
                checked_calls = bind_calls(checked_trace)
                bound = decode_analytical_cache(cache, checked_trace, checked_calls, tile, 3)
                trace = checked_trace
        except BaseException as error:
            if state is not None:
                _restore_with_note(state, error)
            raise
    try:
        engine = StreamingEngine.from_analytical(model, tile_size, trace, bound, cache, **defaults)
        engine._analytical_cache_generated = generated
        if store is not None and generated and not _defer_publish:
            store.save_analytical(cache)
        return engine
    except BaseException as error:
        try:
            if engine is not None:
                engine.restore_analytical()
        except BaseException as restore_error:
            if hasattr(error, "add_note"):
                error.add_note(f"Analytical installation cleanup failed: {restore_error}")
        if generated and state is not None:
            _restore_with_note(state, error)
        raise
