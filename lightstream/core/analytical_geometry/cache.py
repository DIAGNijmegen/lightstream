"""Adapt experimental forward geometry to a measured engine cache."""

import copy
import math

import torch

from .rules import pair


def apply_forward_geometry(measured_cache, result):
    """Copy measured backward fields and replace the supported forward fields."""
    modules, output, transforms = result
    cache = copy.deepcopy(measured_cache)
    align = [1, 1]
    for name, (source, value, module) in modules.items():
        if name not in cache["net_stats"]:
            continue
        entry = cache["net_stats"][name]
        entry["lost"] = value.lost
        entry["output_shape"] = (1, value.channels, value.height, value.width)
        # Module output_stride is the input grid stride in the existing cache.
        # The head output_stride below uses the grid after the final operator.
        entry["output_stride"] = torch.tensor([1, *source.stride])
        local_stride = pair(getattr(module, "stride", 1) or 1)
        entry["stride"] = torch.tensor([1, *local_stride])
        for axis in range(2):
            align[axis] = math.lcm(align[axis], source.stride[axis] * local_stride[axis])

    shape = torch.Size((1, output.channels, output.height, output.width))
    cache["tile_output_shape"] = shape
    cache["tile_output_shapes"] = [shape]
    cache["tile_output_lost"] = output.lost
    cache["tile_output_lost_all"] = [output.lost]
    cache["output_stride"] = torch.tensor([1, *output.stride])
    cache["output_stride_per_output"] = [cache["output_stride"]]
    cache["required_input_alignment"] = tuple(align)
    cache["output_size_transforms_per_output"] = [transforms]
    cache["output_metadata"] = [
        {"path": "output", "stride": output.stride, "shape": tuple(shape)}
    ]
    return cache


# Analytical schema is independent of the legacy measured-cache adapter above.
# Callers must trace on every load and provide a fingerprint for each call's
# configuration; unresolved objects are never accepted as cache data.
ANALYTICAL_SCHEMA = 1


def _data(value, active=None):
    """Normalize finite primitive trees into tagged, unambiguous JSON data."""
    import math
    from .operators.base import Operand

    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite cache data")
        return value
    if isinstance(value, Operand):
        return {"operand": value.binding_id}
    active = set() if active is None else active
    if type(value) in (tuple, list, dict):
        if id(value) in active:
            raise ValueError("cyclic cache data")
        active.add(id(value))
        try:
            if type(value) is dict:
                if any(type(key) is not str for key in value):
                    raise ValueError("cache mapping keys must be strings")
                return {"dict": [[key, _data(value[key], active)] for key in sorted(value)]}
            return {"tuple" if type(value) is tuple else "list": [_data(item, active) for item in value]}
        finally:
            active.remove(id(value))
    raise ValueError(f"unverifiable cache data: {type(value).__qualname__}")


def analytical_fingerprint(trace, calls, tile_size, channels, configuration):
    """Build a data-only identity for a freshly resolved symbolic trace.

    ``configuration(call)`` must return all geometry-relevant configuration
    and provider state as primitive data. It must reject anything it cannot
    verify. Ordinary weights must not be included unless geometry uses them.
    """
    calls = tuple(calls)
    versions = []
    for call in trace.calls:
        identity = call.registration.cache_identity
        if identity[3] is None or type(identity[3]) not in (int, str):
            raise ValueError(f"{call.call_id}: provider version required")
        versions.append((call.call_id, identity))
    graph = tuple((call.call_id, call.target, call.kind, call.args, call.kwargs)
                  for call in trace.calls)
    bound = tuple((call.call_id, call.target, call.args, call.kwargs,
                   call.input_ids, configuration(call)) for call in calls)
    return _data((ANALYTICAL_SCHEMA, tile_size, channels, graph, tuple(versions),
                  bound, trace.image, trace.mask, trace.heads, trace.paths,
                  trace.output_spec, trace.head_groups))


def _grid_data(grid):
    return (grid.height, grid.width, grid.channels, grid.stride, grid.origin,
            (grid.lost.top, grid.lost.left, grid.lost.bottom, grid.lost.right),
            grid.layout, grid.resampled)


def _plan_data(plan):
    return (tuple((call.call_id, call.target, tuple(_grid_data(x) for x in call.inputs),
                   _grid_data(call.output), call.metadata) for call in plan.calls),
            tuple(_grid_data(x) for x in plan.input_grids),
            tuple(_grid_data(x) for x in plan.output_grids), plan.output_paths,
            plan.output_spec, plan.reducer_groups, plan.output_size_transforms,
            plan.minimum_tile_size, plan.required_input_alignment, plan.safe_step,
            plan.input_dependency)


def _unpack(value):
    """Decode only the tagged primitive language; reject malformed values."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        import math
        if math.isfinite(value):
            return value
    if type(value) is dict and set(value) == {"tuple"} and type(value["tuple"]) is list:
        return tuple(_unpack(item) for item in value["tuple"])
    raise ValueError("invalid analytical plan data")


def encode_analytical_cache(trace, calls, plan, tile_size, channels, configuration):
    """Encode a static plan and a freshly traced, explicit identity."""
    return {"schema": ANALYTICAL_SCHEMA,
            "fingerprint": analytical_fingerprint(trace, calls, tile_size, channels, configuration),
            "plan": _data(_plan_data(plan))}


def decode_analytical_cache(cache, trace, calls, tile_size, channels, configuration):
    """Validate the schema and current trace, then rebind live size providers."""
    import json
    from .forward import bind_forward_plan
    from .model_geometry import CallGeometry, ModelGeometry
    from .rules import Spatial
    from lightstream.core.geometry import Lost

    if type(cache) is not dict or set(cache) != {"schema", "fingerprint", "plan"} or type(cache["schema"]) is not int or cache["schema"] != ANALYTICAL_SCHEMA:
        raise ValueError("invalid or stale analytical cache schema")
    expected = analytical_fingerprint(trace, calls, tile_size, channels, configuration)
    if json.dumps(cache["fingerprint"], sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError("analytical cache fingerprint mismatch")
    try:
        entries, inputs, outputs, paths, spec, groups, transforms, minimum, alignment, step, dependency = _unpack(cache["plan"])
        def grid(data):
            height, width, channels, stride, origin, lost, layout, resampled = data
            return Spatial(height, width, channels, stride, origin, Lost(*lost), layout, resampled)
        records = tuple(CallGeometry(call_id, target, tuple(grid(x) for x in sources), grid(output), metadata)
                        for call_id, target, sources, output, metadata in entries)
        plan = ModelGeometry(records, tuple(grid(x) for x in inputs), tuple(grid(x) for x in outputs),
                             paths, spec, groups, transforms, minimum, alignment, step, dependency)
        return bind_forward_plan(plan, calls)
    except (TypeError, KeyError, IndexError, ValueError) as error:
        raise ValueError(f"invalid analytical plan: {error}") from error
