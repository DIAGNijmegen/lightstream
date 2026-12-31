"""Bind FX tile plans locally and coordinate installation across distributed ranks."""
from __future__ import annotations

from dataclasses import replace

import torch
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
        from lightstream.core.analytical_geometry.analysis import tile_pair
        tile_pair(tile_size)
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
                                        _defer_publish=True, _defer_commit=True,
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
                                         registry=registry, cache_only=True, _defer_commit=True,
                                         constructor_options=peer_options)
        except Exception as error:
            failure = _rank_error(rank, "preparation", error)
    failures = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(failures, failure)
    if not any(failures) and rank == 0 and cache_path is not None and engine._analytical_cache_generated:
        try:
            TileCacheStore(cache_path).save_analytical(engine.analytical_cache)
        except Exception as error:
            failure = _rank_error(rank, "publication", error)
    else:
        failure = None
    publication = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(publication, failure)
    failures = [item for item in failures + publication if item]
    if failures:
        rollback_messages = []
        if engine is not None:
            try:
                engine.restore_analytical()
            except Exception as error:
                rollback_messages.append(_rank_error(rank, "installation rollback", error))
            try:
                engine._batch_norm_policy.restore(failed=True)
            except Exception as error:
                rollback_messages.append(_rank_error(rank, "BatchNorm rollback", error))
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
    engine._batch_norm_policy.commit()
    if constructor_options.get("verbose", True):
        _finish_report(engine, rank == 0)
    return engine


def _finish_report(engine, primary=None):
    """Report successful preparation from the installed analytical binding.

    Parameters
    ----------
    engine : StreamingEngine
        Successfully installed analytical engine.
    primary : bool or None
        Whether this rank prints; None determines the current rank.
    """
    bound = getattr(engine, "analytical_plan", None)
    if bound is None:
        return
    if primary is None:
        primary = (not (torch.distributed.is_available() and torch.distributed.is_initialized())
                   or torch.distributed.get_rank() == 0)
    if not primary:
        return
    status = "generated" if engine._analytical_cache_generated else "reused"
    report = (f"Analytical tile plan: {status}.\n"
              f"Minimum square tile: {bound.requirements.minimum_square_tile_size} input pixels per side.\n"
              f"{bound.requirements.explain(bound.geometry)}")
    call_report = _call_border_report(bound.geometry, getattr(engine, "analytical_trace", None))
    if call_report:
        report += "\n" + call_report
    try:
        print(report)
    except Exception:
        # Output failures must not undo committed setup, including custom streams.
        pass


def _call_border_report(geometry, trace):
    """Format finalized call borders in positions on each output grid.

    Parameters
    ----------
    geometry : ModelGeometry
        Finalized geometry containing per-call forward and dependency borders.
    trace : ResolvedTrace or None
        Installed trace used to identify operators and call sites.

    Returns
    -------
    str
        A heading and one line per spatial call, or an empty string when the
        trace is unavailable.
    """
    if trace is None:
        return ""
    calls = {call.call_id: call for call in trace.calls}

    def named(border):
        return (f"Lost(top={border[0]}, left={border[1]}, "
                f"bottom={border[2]}, right={border[3]})")

    lines = ["Spatial call borders (positions on each output grid):"]
    for record in geometry.calls:
        call = calls[record.call_id]
        if call.kind == "call_module":
            native_type = call.registration.target
            module = trace.graph.get_submodule(call.target)
            reference = getattr(module, "_reference_module", module)
            if isinstance(reference, native_type):
                native_type = type(reference)
            label = f"{native_type.__name__} at {record.call_id} (target {call.target})"
        else:
            label = f"{call.target} at {record.call_id}"
        lost = record.output.lost
        forward = (lost.top, lost.left, lost.bottom, lost.right)
        backward = dict(record.metadata).get("dependency_loss")
        backward_text = (f"backward {named(backward)}" if backward is not None
                         else "backward inactive")
        lines.append(f"{label}: forward {named(forward)}; {backward_text}.")
    return "\n".join(lines)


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


def _prepare_analytical(model, tile_size, *args, **kwargs):
    """Apply the fixed BatchNorm policy around the complete preparation transaction."""
    from lightstream.core.engine.batch_norm import FrozenBatchNorm

    defer_commit = kwargs.pop("_defer_commit", False)
    policy = FrozenBatchNorm(model)
    try:
        if kwargs.get("_callback_state") is not None:
            kwargs["_callback_state"] = _capture_callback_state(model)
        engine = _prepare_analytical_impl(model, tile_size, *args, _batch_norm_policy=policy, **kwargs)
        engine._batch_norm_policy = policy
        if not defer_commit:
            policy.commit()
            if (kwargs.get("constructor_options") or {}).get("verbose", True):
                _finish_report(engine)
        return engine
    except BaseException:
        policy.restore(failed=True)
        raise


def _prepare_analytical_impl(model, tile_size, cache_path=None, supplied_cache=None, *,
                        registry=None, cache_only=False, constructor_options=None, _defer_publish=False,
                        _callback_state=None, _direct_engine=None, _tile_shape=None, _batch_norm_policy=None):
    """Prepare through symbolic geometry without invoking tensor forwards.

    Rank zero publishes only after installation and callbacks succeed.
    Direct engine callers can specify a complete NCHW shape.
    """
    from lightstream.core.analytical_geometry.binding import bind_calls
    from lightstream.core.analytical_geometry.cache import _build_trusted_plan, _decode_trusted_bindings
    from lightstream.core.analytical_geometry.cache_fingerprint import analytical_fingerprint
    from lightstream.core.analytical_geometry.forward import bind_forward_plan
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import production_registry
    from lightstream.core.engine.streaming_engine import StreamingEngine

    if supplied_cache is not None and cache_path is not None:
        raise ValueError("Pass either tile_cache or tile_cache_path, not both")
    if _tile_shape is None:
        from lightstream.core.analytical_geometry.analysis import tile_pair
        _tile_shape = (1, 3, *tile_pair(tile_size))
    _, channels, height, width = _tile_shape
    tile = (height, width)
    registry = production_registry() if registry is None else registry
    options = dict(constructor_options or {})
    if "add_keep_modules" in options:
        raise ValueError("add_keep_modules has been retired. Register custom boundaries with leaf=True in the registry.")
    cache_only = options.pop("cache_only", cache_only)
    if type(cache_only) is not bool:
        raise ValueError("cache_only must be a bool")
    before = tuple(options.pop("before_streaming_init_callbacks", ()) or ())
    after = tuple(options.pop("after_streaming_init_callbacks", ()) or ())
    allowed = {"verbose", "deterministic", "saliency", "diagnose_saliency_assembly",
               "copy_to_gpu", "statistics_on_cpu", "normalize_on_gpu", "mean", "std"}
    if _direct_engine is not None:
        allowed.add("dtype")
    if "eps" in options:
        raise ValueError("eps was a measurement tolerance and has been retired. Remove eps for FX preparation.")
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported analytical constructor options: {sorted(unknown)}")
    defaults = {"verbose": True, "deterministic": False, "saliency": False,
                "diagnose_saliency_assembly": False, "copy_to_gpu": False,
                "statistics_on_cpu": True, "normalize_on_gpu": True,
                "mean": None, "std": None}
    defaults.update(options)
    if type(defaults["statistics_on_cpu"]) is not bool:
        raise ValueError("statistics_on_cpu must be a bool. Use True to keep the current model device.")
    if not defaults["statistics_on_cpu"]:
        tensors = tuple(model.parameters()) + tuple(model.buffers())
        if not tensors or any(value.device.type != "cuda" for value in tensors):
            raise ValueError("statistics_on_cpu=False requires a CUDA-placed model; move it to CUDA before preparation")
    trace = trace_calls(model, registry)
    calls = bind_calls(trace)
    store = TileCacheStore(cache_path) if cache_path is not None else None
    cache = store.load_analytical() if store is not None else supplied_cache
    bound = None
    if cache is not None:
        try:
            bound = _decode_trusted_bindings(cache, trace, calls, tile, channels)
        except ValueError:
            if cache_only:
                if type(cache) is dict and "engine_cache_version" in cache:
                    raise ValueError("Retired measured cache in cache-only mode. "
                                     "Remove cache_only once to generate an analytical plan.") from None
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
            _batch_norm_policy.guard()
            if before:
                prepared_trace = trace_calls(model, registry)
                prepared_calls = bind_calls(prepared_trace)
            else:
                prepared_trace, prepared_calls = trace, calls
            prepared_key = analytical_fingerprint(prepared_trace, prepared_calls, tile, channels)
            cache, bound = _build_trusted_plan(prepared_trace, prepared_calls, tile, channels,
                                               prepared_key)
        except BaseException as error:
            if state is not None:
                _restore_with_note(state, error)
            raise
        if before:
            _restore_callback_state(state)
            _batch_norm_policy.refresh_buffers()
        if before:
            restored_trace = trace_calls(model, registry)
            restored_calls = bind_calls(restored_trace)
            restored_key = analytical_fingerprint(restored_trace, restored_calls, tile, channels)
            if restored_key != prepared_key:
                raise ValueError("preparation callbacks changed the analytical graph or configuration")
            trace, calls = restored_trace, restored_calls
            rebound = bind_forward_plan(bound.geometry, calls)
            bound = replace(rebound, requirements=bound.requirements)
        try:
            for callback in after:
                callback(model)
            _batch_norm_policy.guard()
            if after:
                checked_trace = trace_calls(model, registry)
                checked_calls = bind_calls(checked_trace)
                checked_key = analytical_fingerprint(checked_trace, checked_calls, tile, channels)
                if checked_key != prepared_key:
                    raise ValueError("analytical cache fingerprint mismatch after preparation callback")
                rebound = bind_forward_plan(bound.geometry, checked_calls)
                bound = replace(rebound, requirements=bound.requirements)
                trace = checked_trace
        except BaseException as error:
            if state is not None:
                _restore_with_note(state, error)
            raise
    try:
        if _direct_engine is None:
            engine = StreamingEngine.from_analytical(model, tile_size, trace, bound, cache, **defaults)
        else:
            _direct_engine._install_plan(model, _tile_shape, trace, bound, cache, defaults)
            engine = _direct_engine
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
