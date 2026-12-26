"""Adapt experimental forward geometry to a measured engine cache."""

import copy
import math
from hashlib import sha256

import torch

from lightstream.core.geometry import Lost
from .cache_fingerprint import analytical_fingerprint
from .forward import bind_forward_plan
from .model_geometry import CallGeometry, ModelGeometry, _freeze_output_spec
from .rules import Spatial, pair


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


# Analytical plans contain only primitive immutable data. The digest detects
# accidental corruption; it does not authenticate a cache from an adversary.
ANALYTICAL_SCHEMA = 1


def _check_data(value, active=None):
    """Reject live objects, mutable containers, cycles and non-finite floats."""
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is not tuple:
        raise ValueError("analytical plan must contain only immutable data")
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError("cyclic analytical plan data")
    active.add(id(value))
    try:
        for item in value:
            _check_data(item, active)
    finally:
        active.remove(id(value))


def _digest(value):
    try:
        _check_data(value)
        return sha256(repr(value).encode("utf-8")).hexdigest()
    except (RecursionError, UnicodeError, TypeError) as error:
        raise ValueError("invalid analytical plan data") from error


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


def _pair(value, name):
    if type(value) is not tuple or len(value) != 2 or any(type(x) is not int or x <= 0 for x in value):
        raise ValueError(f"{name} must be a positive integer pair")


def _decode_grid(data):
    if type(data) is not tuple or len(data) != 8:
        raise ValueError("invalid grid record")
    height, width, channels, stride, origin, lost, layout, resampled = data
    if any(type(x) is not int or x <= 0 for x in (height, width, channels)):
        raise ValueError("invalid grid dimensions")
    _pair(stride, "stride")
    if type(origin) is not tuple or len(origin) != 2 or any(type(x) is not int for x in origin):
        raise ValueError("invalid grid origin")
    if type(lost) is not tuple or len(lost) != 4 or any(type(x) is not int or x < 0 for x in lost):
        raise ValueError("invalid grid borders")
    if lost[0] + lost[2] >= height or lost[1] + lost[3] >= width:
        raise ValueError("empty grid interior")
    if type(layout) is not str or len(layout) != 4 or set(layout) != set("NCHW") or type(resampled) is not bool:
        raise ValueError("invalid grid layout or resampling flag")
    return Spatial(height, width, channels, stride, origin, Lost(*lost), layout, resampled)


def _decode_plan(payload, trace, calls, tile_size, channels):
    _check_data(payload)
    if type(payload) is not tuple or len(payload) != 11:
        raise ValueError("invalid analytical plan fields")
    entries, inputs, outputs, paths, spec, groups, transforms, minimum, alignment, step, dependency = payload
    if any(type(item) is not tuple for item in (entries, inputs, outputs, paths, spec, groups, transforms)):
        raise ValueError("invalid analytical plan containers")
    if len(inputs) != 1 or len(entries) != len(calls):
        raise ValueError("analytical plan call or input count mismatch")
    input_grid = _decode_grid(inputs[0])
    if (input_grid.height, input_grid.width, input_grid.channels) != (*tile_size, channels):
        raise ValueError("analytical plan input dimensions mismatch")
    if (repr(paths) != repr(tuple(trace.paths)) or
            repr(groups) != repr(tuple(trace.head_groups)) or
            repr(spec) != repr(_freeze_output_spec(trace.output_spec))):
        raise ValueError("analytical plan output structure mismatch")
    if (input_grid.stride != (1, 1) or input_grid.origin != (0, 0) or
            input_grid.lost != Lost(0, 0, 0, 0) or input_grid.layout != "NCHW" or
            input_grid.resampled):
        raise ValueError("invalid initial grid")
    _pair(alignment, "alignment")
    _pair(minimum, "minimum")
    _pair(step, "safe step")
    if any(value % unit for value, unit in zip(step, alignment)):
        raise ValueError("safe step must be a multiple of alignment")
    if (type(dependency) is not tuple or len(dependency) != 2 or
            dependency[0] != trace.image or type(dependency[1]) is not tuple or
            len(dependency[1]) != 4 or
            any(type(x) is not int or x < 0 for x in dependency[1])):
        raise ValueError("invalid input dependency")
    grids = {trace.image: input_grid}
    records = []
    for entry, call in zip(entries, calls):
        if type(entry) is not tuple or len(entry) != 5:
            raise ValueError("invalid call geometry record")
        call_id, target, sources, output, metadata = entry
        if (call_id, target) != (call.call_id, call.target) or type(sources) is not tuple or type(metadata) is not tuple:
            raise ValueError("call geometry identity mismatch")
        source_grids = tuple(_decode_grid(item) for item in sources)
        if len(source_grids) != len(call.input_ids) or any(name not in grids or _grid_data(grid) != _grid_data(grids[name]) for name, grid in zip(call.input_ids, source_grids)):
            raise ValueError(f"{call_id}: call input grids mismatch")
        result = _decode_grid(output)
        grids[call_id] = result
        records.append(CallGeometry(call_id, target, source_grids, result, metadata))
    decoded_outputs = tuple(_decode_grid(item) for item in outputs)
    if len(decoded_outputs) != len(trace.heads) or any(name not in grids or _grid_data(grid) != _grid_data(grids[name]) for name, grid in zip(trace.heads, decoded_outputs)):
        raise ValueError("output grids mismatch")
    if (any(type(group) is not tuple or not group or any(type(index) is not int for index in group) for group in groups) or
            tuple(index for group in groups for index in group) != tuple(range(len(outputs)))):
        raise ValueError("invalid reducer groups")
    if not transforms or repr(transforms[0]) != repr((trace.image, tuple(trace.heads))):
        raise ValueError("invalid output transform header")
    plan = ModelGeometry(tuple(records), (input_grid,), decoded_outputs, paths, spec, groups,
                         transforms, minimum, alignment, step, dependency)
    return bind_forward_plan(plan, calls)


def encode_analytical_cache(trace, calls, plan, tile_size, channels, configuration=None):
    """Encode a static plan and a freshly traced, explicit identity."""
    calls = tuple(calls)
    fingerprint = analytical_fingerprint(trace, calls, tile_size, channels, configuration)
    payload = _plan_data(plan)
    try:
        _decode_plan(payload, trace, calls, tile_size, channels)
    except (RecursionError, TypeError) as error:
        raise ValueError("invalid analytical plan data") from error
    return {"schema": ANALYTICAL_SCHEMA, "fingerprint": fingerprint,
            "plan": payload, "digest": _digest(payload)}


def decode_analytical_cache(cache, trace, calls, tile_size, channels, configuration=None):
    """Validate data and fresh graph bindings, then bind live size providers."""
    if type(cache) is not dict or set(cache) != {"schema", "fingerprint", "plan", "digest"} or type(cache["schema"]) is not int or cache["schema"] != ANALYTICAL_SCHEMA:
        raise ValueError("invalid or stale analytical cache schema")
    calls = tuple(calls)
    expected = analytical_fingerprint(trace, calls, tile_size, channels, configuration)
    try:
        _check_data(expected)
        _check_data(cache["fingerprint"])
    except RecursionError as error:
        raise ValueError("invalid analytical fingerprint data") from error
    if repr(cache["fingerprint"]) != repr(expected):
        raise ValueError("analytical cache fingerprint mismatch")
    if type(cache["digest"]) is not str or cache["digest"] != _digest(cache["plan"]):
        raise ValueError("analytical cache plan digest mismatch")
    try:
        return _decode_plan(cache["plan"], trace, calls, tile_size, channels)
    except (RecursionError, TypeError) as error:
        raise ValueError("invalid analytical plan data") from error
