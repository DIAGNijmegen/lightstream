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

def _module_data(module, external=None):
    """Fingerprint known module configuration without inspecting weight values."""
    from lightstream.core.layers import ChannelLayerNorm, LayerScale, NeighborhoodAttention2D, StreamingMerge
    from lightstream.core.reducers.base import AdditiveReducer

    supported = (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d, nn.Upsample, nn.ReLU,
                 nn.Identity, nn.GELU, nn.Sigmoid, nn.BatchNorm2d, nn.Dropout,
                 nn.LayerNorm, nn.Linear, ChannelLayerNorm, NeighborhoodAttention2D,
                 StreamingMerge, LayerScale)
    if type(module) not in supported and not (isinstance(module, AdditiveReducer)
            and type(module).__module__.startswith("lightstream.core.reducers.")):
        hook = getattr(module, "cache_fingerprint", None)
        if hook is not None and callable(hook):
            external = hook()
        if external is None:
            raise ValueError(f"unverifiable module configuration: {type(module).__qualname__}")
        return _data((type(module).__module__, type(module).__qualname__, module.training, external))
    names = ("training", "kernel_size", "stride", "padding", "dilation", "padding_mode",
             "out_channels", "in_channels", "groups", "ceil_mode", "return_indices",
             "count_include_pad", "divisor_override", "mode", "size", "scale_factor",
             "align_corners", "recompute_scale_factor", "normalized_shape", "num_features",
             "num_channels", "in_features", "out_features", "track_running_stats", "p",
             "inplace", "mask_resize", "mask_resize_mode")
    fields = tuple((name, getattr(module, name)) for name in names if hasattr(module, name))
    weight_shape = tuple(module.weight.shape) if type(module) is LayerScale else None
    running_stats = ((module.running_mean is not None, module.running_var is not None)
                     if type(module) is nn.BatchNorm2d else None)
    hook = getattr(module, "cache_fingerprint", None)
    if hook is not None and not callable(hook):
        raise ValueError("module cache_fingerprint must be callable")
    extension = hook() if hook is not None else None
    return _data((type(module).__module__, type(module).__qualname__, fields,
                  weight_shape, running_stats, extension))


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
        module_config = (_module_data(trace.graph.get_submodule(call.target), external_data.get(call.call_id))
                         if call.kind == "call_module" else None)
        registrations.append((call.call_id, identity, _provider_data(call.registration.geometry), module_config))
    bound = []
    for call in calls:
        config = call.configuration
        if configuration is not None:
            config = external_data[call.call_id]
        elif isinstance(config, nn.Module):
            config = _module_data(config)
        bound.append((call.call_id, call.target, call.args, call.kwargs, call.input_ids, config))
    return _data((1, tile_size, channels, tuple(nodes), tuple(registrations), tuple(bound),
                  trace.image, trace.mask, trace.heads, trace.paths, trace.output_spec,
                  trace.head_groups))
