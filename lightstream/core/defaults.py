"""Explicit built-in analytical registrations.

Each factory returns a fresh registry. Geometry configuration is supplied per
call by the tracer/binder; importing this module never changes a registry.
Production streaming-layer bindings belong to installation, not these defaults.
"""

import operator

import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.registry import OperatorRegistry
from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.reducers.base import AdditiveReducer
from lightstream.core.layers import ChannelLayerNorm, NeighborhoodAttention2D, StreamingMerge
from lightstream.core.analytical_geometry.operators.pointwise import (
    LinearGeometry, PointwiseGeometry, validate_batch_norm,
    validate_channel_layer_norm, validate_dropout, validate_layer_norm,
)
from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.operators.spatial.pooling import PoolingGeometry
from lightstream.core.analytical_geometry.operators.structural import MergeGeometry, PermuteGeometry, reshape_constant


def _builtin_module_configuration(module):
    """Describe built-in geometry options without retaining parameters or values."""
    if isinstance(module, AdditiveReducer) and not type(module).__module__.startswith("lightstream.core.reducers."):
        if not callable(getattr(module, "cache_fingerprint", None)):
            raise ValueError("external reducer requires cache_fingerprint")
        return ()
    names = ("kernel_size", "stride", "padding", "dilation", "padding_mode",
             "out_channels", "in_channels", "groups", "ceil_mode", "return_indices",
             "count_include_pad", "divisor_override", "mode", "size", "scale_factor",
             "align_corners", "recompute_scale_factor", "normalized_shape", "num_features",
             "num_channels", "in_features", "out_features", "track_running_stats", "p",
             "inplace", "mask_resize", "mask_resize_mode")
    fields = tuple((name, getattr(module, name)) for name in names if hasattr(module, name))
    from lightstream.core.layers import LayerScale
    weight_shape = tuple(module.weight.shape) if type(module) is LayerScale else None
    running_stats = ((module.running_mean is not None, module.running_var is not None)
                     if type(module) is nn.BatchNorm2d else None)
    return fields, weight_shape, running_stats


class ConstantTransform:
    """Constant-only shape transform; binder must reject spatial operands."""

    version = 1

    def __init__(self, mode):
        self.mode = mode

    def evaluate(self, context, shape, arguments, *, spatial, kwargs=()):
        """Evaluate a constant shape; the binder must classify the operand.

        Keyword dimensions are rejected until the binder resolves them. This
        prevents a keyword-only reshape from silently becoming a scalar shape.
        """
        if kwargs:
            raise UnsupportedGeometryError(
                context.target, context.call_id, "unresolved constant-transform keyword arguments",
                "resolve size or shape once into positional dimensions before evaluation",
            )
        if spatial:
            raise UnsupportedGeometryError(
                context.target, context.call_id, "constant transform cannot reshape a spatial grid",
                "use this transform only on nonspatial constants",
            )
        if self.mode == "reshape":
            return reshape_constant(context, shape, arguments)
        if len(arguments) != 1 or type(arguments[0]) is not int or not shape or not -shape[0] <= arguments[0] < shape[0]:
            raise UnsupportedGeometryError(
                context.target, context.call_id, "constant indexing requires a valid integer index",
                "supply one in-range integer index",
            )
        return tuple(shape[1:])


class _TerminalReducerGeometry:
    """Marker resolved by tracing; terminal payloads are projected separately."""

    version = 1

    def forward(self, context):
        raise ValueError(f"{context.call_id}: terminal reducer requires payload projection")

    def backward(self, context, forward, output_lost):
        raise ValueError(f"{context.call_id}: terminal reducer requires payload projection")


class _ModuleMergeGeometry:
    """Select a merge rule from the invocation's module configuration."""

    version = 1

    @staticmethod
    def _provider(context):
        return MergeGeometry(context.configuration.mode)

    def tile_rule(self, call):
        """Apply the registered binary rule using this module's configured mode."""
        return self._provider(call).tile_rule(call)

    def forward(self, context):
        return self._provider(context).forward(context)

    def backward(self, context, forward, output_lost):
        return self._provider(context).backward(context, forward, output_lost)

    def output_size(self, input_sizes, metadata):
        return MergeGeometry("add").output_size(input_sizes, metadata)


def register_pointwise(registry):
    """Register native unary and channel-local pointwise rules."""
    plain = PointwiseGeometry()
    registry.register_modules(nn.ReLU, nn.Identity, nn.GELU, nn.Sigmoid, nn.Tanh,
                              geometry=plain, leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_functions(F.gelu, F.softplus, torch.relu, torch.sigmoid, torch.logit, geometry=plain)
    registry.register_methods("sigmoid", "logit", geometry=plain)
    registry.register_module(nn.BatchNorm2d, geometry=PointwiseGeometry(validate_batch_norm), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(nn.Dropout, geometry=PointwiseGeometry(validate_dropout), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(ChannelLayerNorm, geometry=PointwiseGeometry(validate_channel_layer_norm), leaf=True, module_configuration=_builtin_module_configuration)
    norm = PointwiseGeometry(validate_layer_norm)
    registry.register_module(nn.LayerNorm, geometry=norm, leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_function(F.layer_norm, geometry=norm)
    registry.register_module(nn.Linear, geometry=LinearGeometry(), leaf=True, module_configuration=_builtin_module_configuration)


def register_spatial(registry):
    """Register spatial windows and integer interpolation."""
    registry.register_module(nn.Conv2d, geometry=ConvolutionGeometry(), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(nn.MaxPool2d, geometry=PoolingGeometry("max"), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(nn.AvgPool2d, geometry=PoolingGeometry("average"), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(nn.Upsample, geometry=InterpolationGeometry(), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(NeighborhoodAttention2D, geometry=NeighborhoodAttentionGeometry(), leaf=True, module_configuration=_builtin_module_configuration)


def register_structural(registry):
    """Register merges and static spatial-axis permutation."""
    registry.register_functions(operator.add, torch.add, operator.iadd, geometry=MergeGeometry("add"))
    registry.register_functions(operator.mul, torch.mul, geometry=MergeGeometry("multiply"))
    registry.register_method("mul", geometry=MergeGeometry("multiply"))
    registry.register_method("permute", geometry=PermuteGeometry())
    registry.register_methods("reshape", "view", geometry=ConstantTransform("reshape"))
    registry.register_function(operator.getitem, geometry=ConstantTransform("getitem"))
    registry.register_module(StreamingMerge, geometry=_ModuleMergeGeometry(), leaf=True, module_configuration=_builtin_module_configuration)
    registry.register_module(AdditiveReducer, geometry=_TerminalReducerGeometry(),
                             leaf=True, include_subclasses=True, module_configuration=_builtin_module_configuration)


def default_registry():
    """Return an independent registry populated with built-in rules."""
    registry = OperatorRegistry()
    register_pointwise(registry)
    register_spatial(registry)
    register_structural(registry)
    return registry


def validate_layer_scale(context, source):
    """Allow only static scales broadcasting over the channel axis."""
    if len(source.layout) != 4 or sorted(source.layout) != ["C", "H", "N", "W"]:
        raise UnsupportedGeometryError(context.target, context.call_id,
                                       "LayerScale requires a four-axis feature layout",
                                       "supply a layout containing N, C, H and W once")
    shape = tuple(context.configuration.weight.shape)
    limits = tuple(source.channels if axis == "C" else 1 for axis in source.layout)
    if len(shape) > len(limits) or any(
            type(size) is not int or size not in (1, limit)
            for size, limit in zip(reversed(shape), reversed(limits))):
        raise UnsupportedGeometryError(context.target, context.call_id,
                                       "LayerScale requires scalar or channel-only broadcasting",
                                       "match channels and use singleton non-channel dimensions")

def production_registry():
    """Return fresh analytical defaults with explicit installation bindings.

    This factory does not activate installation. Existing registries remain
    independent, and opaque module boundaries retain their original geometry.
    """
    from lightstream.core.layers import (
        LayerScale, StreamingChannelLayerNorm, StreamingConv2d,
        StreamingLayerScale, StreamingNeighborhoodAttention2D, StreamingUpsample2d,
    )
    from lightstream.core.reducers.adapter import ReducerAdapter

    registry = default_registry()
    layers = (
        (StreamingConv2d, ConvolutionGeometry(), False),
        (StreamingUpsample2d, InterpolationGeometry(), False),
        (StreamingNeighborhoodAttention2D, NeighborhoodAttentionGeometry(), False),
        (StreamingChannelLayerNorm, PointwiseGeometry(validate_channel_layer_norm), False),
        (StreamingLayerScale, PointwiseGeometry(validate_layer_scale), False),
        (ReducerAdapter, _TerminalReducerGeometry(), True),
    )
    for layer, geometry, subclasses in layers:
        registry.register_streaming_layer(
            layer, geometry=geometry, leaf=True, include_subclasses=subclasses,
            module_configuration=_builtin_module_configuration,
            replace=layer.reference_type is not LayerScale,
        )
    return registry
