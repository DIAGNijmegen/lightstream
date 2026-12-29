"""Conservative, data-only identities for freshly resolved analytical traces."""

import math

import torch
from torch import nn
from torch.fx import Node

from .operators.base import Operand


def _data(value, active=None):
    """Tag supported primitive trees, rejecting cycles and live objects."""
    from torch.fx.immutable_collections import immutable_dict, immutable_list

    if value is None or type(value) in (bool, int, str):
        return (type(value).__name__, value)
    if type(value) is float and math.isfinite(value):
        return ("float", value)
    if type(value) is Operand:
        return ("operand", _data(value.binding_id, active))
    if isinstance(value, Node):
        return ("node", _data(value.name, active))
    active = set() if active is None else active
    if type(value) in (tuple, list, dict, immutable_list, immutable_dict, slice):
        if id(value) in active:
            raise ValueError("cyclic fingerprint data")
        active.add(id(value))
        try:
            if type(value) is slice:
                return ("slice", tuple(_data(v, active) for v in (value.start, value.stop, value.step)))
            if type(value) in (dict, immutable_dict):
                if any(type(key) is not str for key in value):
                    raise ValueError("unverifiable fingerprint mapping key")
                return ("dict", tuple((key, _data(value[key], active)) for key in sorted(value)))
            tag = "tuple" if type(value) is tuple else "list"
            return (tag, tuple(_data(item, active) for item in value))
        finally:
            active.remove(id(value))
    raise ValueError(f"unverifiable fingerprint data: {type(value).__qualname__}")

def _module_data(module, registration, external=None):
    """Describe module options through its registration or explicit hook."""
    hook = getattr(module, "cache_fingerprint", None)
    if hook is not None and not callable(hook):
        raise ValueError("module cache_fingerprint must be callable")
    declaration = registration.module_configuration
    if declaration is not None and not callable(declaration):
        raise ValueError("module_configuration must be callable")
    if declaration is not None:
        declared = declaration(module)
        if declared is None:
            raise ValueError("module_configuration must return explicit data")
    elif external is not None:
        declared = external
    elif hook is not None:
        declared = ()
    elif getattr(registration.geometry, "geometry_independent", False) is True:
        declared = ()
    else:
        raise ValueError(f"unverifiable module configuration: {type(module).__qualname__}")
    extension = hook() if hook is not None else None
    if hook is not None and extension is None:
        raise ValueError("module cache_fingerprint must return explicit data")
    return _data((type(module).__module__, type(module).__qualname__, module.training, declared, extension))


def _provider_data(provider):
    """Accept only known default providers or explicitly data-described extensions."""
    hook = getattr(provider, "cache_fingerprint", None)
    if hook is not None:
        if not callable(hook):
            raise ValueError("provider cache_fingerprint must be callable")
        return _data(hook())
    module = type(provider).__module__
    if not (module.startswith("lightstream.core.analytical_geometry.operators.")
            or module == "lightstream.core.defaults"):
        raise ValueError(f"provider {type(provider).__qualname__} requires cache_fingerprint")
    state = []
    for key, value in sorted(vars(provider).items()):
        if callable(value):
            if getattr(value, "__module__", "") not in ("lightstream.core.analytical_geometry.operators.pointwise.normalization", "lightstream.core.defaults"):
                raise ValueError(f"unverifiable provider callable {key}")
            value = (value.__module__, value.__qualname__)
        state.append((key, value))
    return _data(tuple(state))


def analytical_fingerprint(trace, calls, tile_size, channels, configuration=None):
    """Fingerprint trace, registrations, configuration and static attributes.

    ``configuration(call)`` optionally supplies primitive data for an external
    call configuration. External providers must define ``cache_fingerprint()``.
    Tensor attributes contribute shape and dtype only, never their values.
    """
    if (type(tile_size) is not tuple or len(tile_size) != 2 or
            any(type(x) is not int or x <= 0 for x in tile_size) or
            type(channels) is not int or channels <= 0):
        raise ValueError("tile_size and channels must be positive integers")
    return _graph_identity(trace, calls, tile_size, channels, configuration)


def geometry_fingerprint(trace, calls, channels):
    """Fingerprint a trace before a tile is chosen, without a sentinel grid."""
    return _graph_identity(trace, calls, None, channels, None)


def _graph_identity(trace, calls, tile_size, channels, configuration):
    nodes = []
    for node in trace.graph.graph.nodes:
        if node.op == "get_attr":
            value = trace.graph
            for part in node.target.split("."):
                value = getattr(value, part)
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{node.name}: unverifiable attribute")
            detail = (tuple(value.shape), str(value.dtype))
        else:
            detail = None
        target = node.target if type(node.target) is str else (
            getattr(node.target, "__module__", ""), getattr(node.target, "__qualname__", ""))
        nodes.append((node.name, node.op, target, node.args, dict(node.kwargs), detail))
    calls = tuple(calls)
    external_data = {call.call_id: configuration(call) for call in calls} if configuration else {}
    registrations = []
    for call in trace.calls:
        identity = call.registration.cache_identity
        if type(identity[3]) not in (int, str) or identity[3] == "":
            raise ValueError(f"{call.call_id}: provider version required")
        module_config = (_module_data(trace.graph.get_submodule(call.target), call.registration, external_data.get(call.call_id))
                         if call.kind == "call_module" else None)
        registrations.append((call.call_id, identity, _provider_data(call.registration.geometry), module_config))
    bound = []
    for call in calls:
        config = call.configuration
        if configuration is not None:
            config = external_data[call.call_id]
        elif isinstance(config, nn.Module):
            config = _module_data(config, call.registration, external_data.get(call.call_id))
        bound.append((call.call_id, call.target, call.args, call.kwargs, call.input_ids, config))
    return _data((1, tile_size, channels, tuple(nodes), tuple(registrations), tuple(bound),
                  trace.image, trace.mask, trace.heads, trace.paths, trace.output_spec,
                  trace.head_groups))
