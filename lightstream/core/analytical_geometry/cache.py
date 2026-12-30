"""Encode and validate immutable analytical geometry, one plan per trace."""

import math
from dataclasses import replace
from hashlib import sha256

from lightstream.core.geometry import Lost
from .alignment import _finalize_trusted_plan
from .requirements import derive_requirements
from .binding import bind_calls
from .cache_fingerprint import analytical_fingerprint
from .forward import bind_forward_plan, build_forward_plan
from .model_geometry import CallGeometry, ModelGeometry, _freeze_output_spec
from .spatial import Spatial


# Analytical plans contain only primitive immutable data. The digest detects
# accidental corruption; it does not authenticate a cache from an adversary.
ANALYTICAL_SCHEMA = 3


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
            grid.layout, grid.resampled, grid.phase)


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
    if type(data) is not tuple or len(data) != 9:
        raise ValueError("invalid grid record")
    height, width, channels, stride, origin, lost, layout, resampled, phase = data
    if any(type(x) is not int or x <= 0 for x in (height, width, channels)):
        raise ValueError("invalid grid dimensions")
    _pair(stride, "stride")
    if type(origin) is not tuple or len(origin) != 2 or any(type(x) is not int for x in origin):
        raise ValueError("invalid grid origin")
    if type(phase) is not tuple or len(phase) != 2 or any(type(x) is not int for x in phase):
        raise ValueError("invalid grid phase")
    if type(lost) is not tuple or len(lost) != 4 or any(type(x) is not int or x < 0 for x in lost):
        raise ValueError("invalid grid borders")
    if lost[0] + lost[2] >= height or lost[1] + lost[3] >= width:
        raise ValueError("empty grid interior")
    if type(layout) is not str or len(layout) != 4 or set(layout) != set("NCHW") or type(resampled) is not bool:
        raise ValueError("invalid grid layout or resampling flag")
    return Spatial(height, width, channels, stride, origin, Lost(*lost), layout, resampled, phase)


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
            input_grid.resampled or input_grid.phase != (0, 0)):
        raise ValueError("invalid initial grid")
    _pair(alignment, "alignment")
    _pair(minimum, "minimum")
    _pair(step, "safe step")
    if any(value > limit for value, limit in zip(minimum, tile_size)):
        raise ValueError("minimum exceeds tile size")
    if any(value > ((size + unit - 1) // unit) * unit
           for value, size, unit in zip(step, tile_size, alignment)):
        raise ValueError("safe step exceeds aligned tile extent")
    if any(value % unit for value, unit in zip(step, alignment)):
        raise ValueError("safe step must be a multiple of alignment")
    if (type(dependency) is not tuple or len(dependency) != 2 or
            dependency[0] != trace.image or type(dependency[1]) is not tuple or
            len(dependency[1]) != 4 or
            any(type(x) is not int or x < 0 for x in dependency[1])):
        raise ValueError("invalid input dependency")
    border = dependency[1]
    if border[0] + border[2] >= tile_size[0] or border[1] + border[3] >= tile_size[1]:
        raise ValueError("input dependency consumes tile")
    grids = {trace.image: input_grid}
    records = []
    if len(transforms) != len(calls) + 1:
        raise ValueError("invalid output transform count")
    for entry, call, instruction in zip(entries, calls, transforms[1:]):
        if type(entry) is not tuple or len(entry) != 5:
            raise ValueError("invalid call geometry record")
        call_id, target, sources, output, metadata = entry
        if (call_id, target) != (call.call_id, call.target) or type(sources) is not tuple or type(metadata) is not tuple:
            raise ValueError("call geometry identity mismatch")
        source_grids = tuple(_decode_grid(item) for item in sources)
        if len(source_grids) != len(call.input_ids) or any(name not in grids or _grid_data(grid) != _grid_data(grids[name]) for name, grid in zip(call.input_ids, source_grids)):
            raise ValueError(f"{call_id}: call input grids mismatch")
        if any(type(item) is not tuple or len(item) != 2 or type(item[0]) is not str for item in metadata):
            raise ValueError("invalid call metadata")
        fields = dict(metadata)
        if len(fields) != len(metadata) or set(fields) not in (
                {"size_metadata", "alignment"},
                {"size_metadata", "alignment", "dependency_loss", "operand_dependencies"}):
            raise ValueError("invalid call metadata fields")
        _pair(fields["alignment"], "call alignment")
        if type(instruction) is not tuple or len(instruction) != 5 or repr(fields["size_metadata"]) != repr(instruction[4]):
            raise ValueError("call size metadata mismatch")
        if "dependency_loss" in fields:
            loss, operands = fields["dependency_loss"], fields["operand_dependencies"]
            if type(loss) is not tuple or len(loss) != 4 or any(type(x) is not int or x < 0 for x in loss):
                raise ValueError("invalid call dependency")
            if type(operands) is not tuple:
                raise ValueError("invalid operand dependencies")
            seen = set()
            for item in operands:
                if type(item) is not tuple or len(item) != 2 or type(item[0]) is not str:
                    raise ValueError("invalid operand dependencies")
                name, border = item
                if name not in call.input_ids or name in seen:
                    raise ValueError("invalid operand dependencies")
                seen.add(name)
                if type(border) is not tuple or len(border) != 4 or any(type(x) is not int or x < 0 for x in border):
                    raise ValueError("invalid operand dependency borders")
                source = source_grids[call.input_ids.index(name)]
                if border[0] + border[2] >= source.height or border[1] + border[3] >= source.width:
                    raise ValueError("operand dependency consumes input grid")
            if seen != set(call.input_ids):
                raise ValueError("invalid operand dependencies")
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


def encode_analytical_cache(trace, calls, tile_size, channels, configuration=None, *,
                            _analysis=None, _report=None):
    """Derive and encode a finalized plan from the freshly resolved trace."""
    calls = tuple(calls)
    fresh_calls = bind_calls(trace)
    fingerprint = analytical_fingerprint(trace, calls, tile_size, channels, configuration)
    _check_data(fingerprint)
    if repr(fingerprint) != repr(analytical_fingerprint(trace, fresh_calls, tile_size, channels, configuration)):
        raise ValueError("supplied calls do not match trace bindings")

    if _analysis is None:
        requirements = derive_requirements(fresh_calls, trace.image, trace.heads, trace.paths,
                                           trace.head_groups)
    else:
        from .analysis import GeometryAnalysis
        from .cache_fingerprint import geometry_fingerprint
        if (type(_analysis) is not GeometryAnalysis or _analysis._trace is not trace or
                repr(geometry_fingerprint(trace, fresh_calls, channels)) != repr(_analysis._identity)):
            raise ValueError("geometry changed since analysis; analyze the current model again")
        requirements = _analysis.requirements
    cache, bound = _build_trusted_plan(trace, fresh_calls, tile_size, channels,
                                       fingerprint, requirements)
    # This externally callable encoder checks that the serialized representation
    # can be decoded. Preparation uses the already-bound result directly.
    try:
        _decode_plan(cache["plan"], trace, fresh_calls, tile_size, channels)
    except (RecursionError, TypeError) as error:
        raise ValueError("invalid analytical plan data") from error
    if _report is not None:
        _report(requirements.explain(bound.geometry))
    return cache


def _build_trusted_plan(trace, calls, tile_size, channels, fingerprint, requirements=None, report=None):
    """Build once from bindings resolved inside the current transaction."""
    _check_data(fingerprint)
    if requirements is None:
        requirements = derive_requirements(calls, trace.image, trace.heads, trace.paths,
                                           trace.head_groups)
    requirements.check(tile_size)
    geometry = build_forward_plan(calls, trace.image, tile_size, channels,
                                  trace.heads, trace.paths, trace.output_spec, trace.head_groups)
    initial = bind_forward_plan(geometry, calls)
    plan, _ = _finalize_trusted_plan(initial, calls, requirements.minimum_tile_size)
    if plan.required_input_alignment != requirements.required_input_alignment:
        raise ValueError("tile_rule alignment disagrees with the concrete forward geometry")
    bound = replace(initial, geometry=plan, requirements=requirements)
    payload = _plan_data(plan)
    if report is not None:
        report(requirements.explain(plan))
    cache = {"schema": ANALYTICAL_SCHEMA, "fingerprint": fingerprint,
             "plan": payload, "digest": _digest((ANALYTICAL_SCHEMA, fingerprint, payload))}
    return cache, bound


def _fingerprint_location(saved, expected):
    """Locate a strict mismatch without printing model or provider data."""
    # The outer tuple and all nested sequences carry a type tag and payload.
    # Only use the live schema to name fields. Untrusted cache data can have
    # a different structure even after the primitive-data check.
    fields = ("version", "tile size", "channels", "nodes", "registrations", "bindings",
              "image", "mask", "heads", "paths", "output structure", "head groups")

    def is_sequence(value):
        return (type(value) is tuple and len(value) == 2 and value[0] == "tuple"
                and type(value[1]) is tuple)

    if not is_sequence(saved):
        return "root"
    for field, cached, live in zip(fields, saved[1], expected[1]):
        if repr(cached) == repr(live):
            continue
        if field in ("nodes", "registrations", "bindings") and is_sequence(cached):
            for index, (old, new) in enumerate(zip(cached[1], live[1])):
                if repr(old) != repr(new):
                    return f"{field}[{index}]"
            return f"{field} count"
        return field
    return "root"


def decode_analytical_cache(cache, trace, calls, tile_size, channels, configuration=None):
    """Validate data and bind providers resolved from the current trace.

    ``calls`` is retained for API compatibility. Decoding ignores those
    potentially stale bindings and derives its bindings from ``trace``.
    """
    return _decode_trusted_bindings(cache, trace, bind_calls(trace), tile_size, channels, configuration)


def _decode_trusted_bindings(cache, trace, fresh_calls, tile_size, channels, configuration=None, *,
                             expected=None):
    """Validate external cache data using bindings just resolved by the caller."""
    if type(cache) is not dict or set(cache) != {"schema", "fingerprint", "plan", "digest"} or type(cache["schema"]) is not int or cache["schema"] != ANALYTICAL_SCHEMA:
        raise ValueError("invalid or stale analytical cache schema")
    if expected is None:
        expected = analytical_fingerprint(trace, fresh_calls, tile_size, channels, configuration)
    try:
        _check_data(expected)
        _check_data(cache["fingerprint"])
    except RecursionError as error:
        raise ValueError("invalid analytical fingerprint data") from error
    if repr(cache["fingerprint"]) != repr(expected):
        location = _fingerprint_location(cache["fingerprint"], expected)
        raise ValueError(f"analytical cache fingerprint mismatch at {location}")
    if type(cache["digest"]) is not str or cache["digest"] != _digest((ANALYTICAL_SCHEMA, expected, cache["plan"])):
        raise ValueError("analytical cache plan digest mismatch")
    try:
        rebound = _decode_plan(cache["plan"], trace, fresh_calls, tile_size, channels)
        # A digest alone does not prove a declared lower bound or phase.
        # Only invert static rules on hits. No forward, backward or size callbacks.
        minimum = derive_requirements(fresh_calls, trace.image, trace.heads, trace.paths,
                                      trace.head_groups)
        minimum.check(tile_size)
        if (minimum.minimum_tile_size != rebound.geometry.minimum_tile_size or
                minimum.required_input_alignment != rebound.geometry.required_input_alignment):
            raise ValueError("cached minimum or alignment differs from analytical requirements")
        return replace(rebound, requirements=minimum)
    except (RecursionError, TypeError) as error:
        raise ValueError("invalid analytical plan data") from error
