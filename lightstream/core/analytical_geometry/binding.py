"""Bind resolved FX calls to call-local geometry configurations.

This transient adapter reads tensor shapes only; no model forward or tensor
sampling is performed. Constant transforms never receive a spatial operand.
"""

from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.defaults import ConstantTransform
from lightstream.core.reducers.base import AdditiveReducer


def _error(call, assumption, remedy):
    raise UnsupportedGeometryError(call.target, call.call_id, assumption, remedy)


def _walk(value):
    if isinstance(value, Operand):
        yield value.binding_id
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)


def _replace(value, constants):
    if isinstance(value, Operand) and value.binding_id in constants:
        return constants[value.binding_id]
    if isinstance(value, tuple):
        return tuple(_replace(item, constants) for item in value)
    if isinstance(value, list):
        return [_replace(item, constants) for item in value]
    if isinstance(value, dict):
        return {key: _replace(item, constants) for key, item in value.items()}
    return value


def _argument(call, args, kwargs, index, name):
    if index < len(args):
        if name in kwargs:
            _error(call, f"duplicate {name}", f"supply {name} once")
        return args[index]
    if name not in kwargs:
        _error(call, f"missing {name}", f"supply {name} once")
    return kwargs[name]


def _validate_reducer_channel(context, grid):
    """Treat the auxiliary NHW field as the N1HW grid restored by the reducer."""
    if grid.layout != "NCHW" or grid.channels != 1:
        raise UnsupportedGeometryError(
            context.target, context.call_id, "expected a single NCHW channel",
            "project the auxiliary field to one channel before selecting it",
        )


def _reducer_channel(call, graph):
    """Recognize only field[:, 0] used exclusively as auxiliary reducer input."""
    if len(call.args) != 2 or call.kwargs:
        return False
    index = call.args[1]
    if (type(index) is not tuple or len(index) != 2 or type(index[0]) is not slice
            or index[0] != slice(None) or type(index[1]) is not int or index[1] != 0):
        return False
    node = next(node for node in graph.graph.nodes if node.name == call.call_id)
    return bool(node.users) and all(
        user.op == "call_module" and isinstance(graph.get_submodule(user.target), AdditiveReducer)
        and user.args[0] is not node and node in user.args[1:]
        for user in node.users
    )


def bind_calls(resolved_trace):
    """Resolve metadata-only constants and configuration for forward planning.

    Returns a tuple of ForwardCall objects. Reducers terminate at their spatial
    payloads and are omitted; public heads and groups remain on the trace.
    """
    from lightstream.core.analytical_geometry.forward import ForwardCall

    constants = {}
    for node in resolved_trace.graph.graph.nodes:
        if node.op == "get_attr":
            value = resolved_trace.graph
            for part in node.target.split("."):
                value = getattr(value, part)
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{node.name}: expected a tensor attribute")
            constants[node.name] = tuple(value.shape)
    spatial = {resolved_trace.image}
    result = []
    for call in resolved_trace.calls:
        module = resolved_trace.graph.get_submodule(call.target) if call.kind == "call_module" else None
        if isinstance(module, AdditiveReducer):
            continue
        provider = call.registration.geometry
        raw_args, raw_kwargs = call.args, dict(call.kwargs)
        if isinstance(provider, ConstantTransform):
            if not raw_args or not isinstance(raw_args[0], Operand):
                _error(call, "constant transform needs a bound input", "supply a constant tensor")
            key = raw_args[0].binding_id
            if provider.mode == "getitem" and key in spatial and _reducer_channel(call, resolved_trace.graph):
                # The reducer restores the singleton axis before cropping. Keep
                # the original FX call and fingerprint, and plan its H/W as identity.
                rule = replace(call.registration, geometry=PointwiseGeometry(_validate_reducer_channel))
                result.append(ForwardCall(call.call_id, call.target, (raw_args[0],), (),
                                          (key,), None, rule))
                spatial.add(call.call_id)
                continue
            if key not in constants:
                _error(call, "constant transform cannot reshape a spatial grid", "use a nonspatial constant")
            args = raw_args[1:]
            keywords = tuple(raw_kwargs.items())
            if provider.mode == "reshape" and keywords:
                if len(keywords) != 1 or keywords[0][0] not in ("size", "shape") or args:
                    _error(call, "invalid reshape dimensions", "supply dimensions once")
                args, keywords = (keywords[0][1],), ()
            constants[call.call_id] = provider.evaluate(call, constants[key], args,
                                                         spatial=False, kwargs=keywords)
            continue
        args = _replace(raw_args, constants)
        kwargs = tuple((name, _replace(value, constants)) for name, value in call.kwargs)
        ids = tuple(dict.fromkeys(_walk((args, dict(kwargs)))))
        if not ids or any(key not in spatial for key in ids):
            _error(call, "unresolved spatial operand", "bind each input to a preceding spatial call")
        keyword_map = dict(kwargs)
        if len(keyword_map) != len(kwargs):
            _error(call, "duplicate keyword arguments", "supply each argument once")
        configuration = module
        if isinstance(module, nn.Upsample):
            if module.size is not None:
                _error(call, "explicit upsample size is unsupported", "use a fixed integer scale")
            configuration = (module.mode, module.scale_factor, module.align_corners)
        elif isinstance(module, nn.LayerNorm):
            configuration = module.normalized_shape
        elif call.registration.target is F.layer_norm:
            configuration = _argument(call, args, keyword_map, 1, "normalized_shape")
        elif call.kind == "call_method" and call.target == "permute":
            dimensions = args[1:]
            if not dimensions and "dims" in keyword_map:
                dimensions = (keyword_map["dims"],)
            if len(dimensions) == 1 and isinstance(dimensions[0], (tuple, list)):
                dimensions = tuple(dimensions[0])
            configuration = dimensions
        result.append(ForwardCall(call.call_id, call.target, args, kwargs,
                                  ids, configuration, call.registration))
        spatial.add(call.call_id)
    return tuple(result)
