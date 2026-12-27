"""Translate between reference and streaming layers in a measured model tree.

Each rule pairs forward installation with its reference reset and carries
the wrapper-specific traversal rules. Per-layer geometry follows the
module instance that will be used at the next stage.
"""

import torch

from lightstream.core.geometry import Lost
from lightstream.core.layers.conv import StreamingConv2d
from lightstream.core.layers.upsample import StreamingUpsample2d
from lightstream.core.layers.layer_norm import ChannelLayerNorm, StreamingChannelLayerNorm
from lightstream.core.layers.layer_scale import LayerScale, StreamingLayerScale
from lightstream.core.layers.neighborhood_attention import NeighborhoodAttention2D, StreamingNeighborhoodAttention2D
from lightstream.core.reducers import AdditiveReducer
from lightstream.core.reducers.adapter import ReducerAdapter

def convert_modules_for_streaming(module, geometry, reducers):
    """Install streaming layers in a measured module tree.

    Parameters
    ----------
    module : torch.nn.Module
        Root to convert; child references can be replaced in place.
    geometry : ModelTileGeometry
        Per-layer measurements, rekeyed to replacement modules.
    reducers : list
        Mutable collection receiving each installed reducer adapter.

    Returns
    -------
    torch.nn.Module
        Converted root, which may differ from the input root.
    """
    mod, leaf = module, False
    for source_type, _, convert, _, leaf, _ in _CONVERSION_RULES:
        if isinstance(module, source_type):
            if source_type is NeighborhoodAttention2D and isinstance(module, StreamingNeighborhoodAttention2D):
                mod, leaf = module, True
            else:
                mod = convert(module, geometry, reducers)
            break
    else:
        leaf = False
    if not leaf:
        for name, child in module.named_children():
            mod.add_module(name, convert_modules_for_streaming(child, geometry, reducers))
    return mod

def _convert_conv(module, geometry, reducers):
    """Wrap a convolution when tile measurement recorded its geometry.

    Parameters
    ----------
    module : torch.nn.Conv2d
        Reference convolution to inspect.
    geometry : ModelTileGeometry
        Receives the statistics under the streaming module key after transfer.
    reducers : list of ReducerAdapter
        Shared conversion accumulator, unused for convolutions.

    Returns
    -------
    torch.nn.Conv2d
        Streaming convolution with measured lost regions and output stride,
        or the original convolution if there are no measurements.
    """
    mod = module
    if module in geometry.module_stats:
        mod = StreamingConv2d.from_torch_conv2d(module)
        mod.grad_lost = geometry.module_stats[module]["grad_lost"]
        mod.output_stride = geometry.module_stats[module]["output_stride"]
        geometry.module_stats[mod] = geometry.module_stats[module]
        del geometry.module_stats[module]
    return mod

def _convert_neighborhood_attention(module, geometry, reducers):
    """Build streaming attention using measured spatial support when available.

    Parameters
    ----------
    module : NeighborhoodAttention2D
        Reference attention layer.
    geometry : ModelTileGeometry
        Per-layer measurement map, rekeyed to the wrapper if an entry exists.
    reducers : list of ReducerAdapter
        Shared conversion accumulator, unused for attention.

    Returns
    -------
    StreamingNeighborhoodAttention2D
        Wrapper with measured output stride and border losses where recorded.
    """
    mod = StreamingNeighborhoodAttention2D.from_reference(module)
    if module in geometry.module_stats:
        stats = geometry.module_stats[module]
        mod.grad_lost = stats.get("grad_lost", module.directional_spatial_support)
        mod.output_stride = stats.get("output_stride", torch.tensor([1, 1, 1]))
        geometry.module_stats[mod] = stats
        del geometry.module_stats[module]
    return mod

def _convert_upsample(module, geometry, reducers):
    """Wrap interpolation and install mode-specific forward/backward geometry.

    Parameters
    ----------
    module : torch.nn.Upsample
        Interpolation to wrap, including scale and mode.
    geometry : ModelTileGeometry
        Measurement state. Older entries can be supplemented with the stride
        immediately before upsampling, derived from output stride and scale.
    reducers : list of ReducerAdapter
        Shared conversion accumulator, unused for interpolation.

    Returns
    -------
    StreamingUpsample2d
        Wrapper with output-grid losses and, for bilinear mode, the measured
        input-grid backward losses when available.
    """
    mod = StreamingUpsample2d.from_torch_upsample(module)
    if module in geometry.module_stats:
        stats = geometry.module_stats[module]
        mod.grad_lost = stats.get("grad_lost", Lost(0, 0, 0, 0))
        mod.output_stride = stats.get(
            "post_upsample_output_stride",
            stats.get("output_stride", torch.tensor([1, 1, 1])),
        )
        mod.pre_upsample_output_stride = stats.get("pre_upsample_output_stride")
        if mod.pre_upsample_output_stride is None:
            scale_h, scale_w = stats.get("scale_factor_hw", (mod.scale_factor, mod.scale_factor))
            if isinstance(scale_h, tuple):
                scale_h, scale_w = scale_h[-2], scale_h[-1]
            if scale_h is None or scale_w is None:
                scale_h, scale_w = 1.0, 1.0
            mod.pre_upsample_output_stride = mod.output_stride.clone().detach().to(torch.float32)
            mod.pre_upsample_output_stride[1] *= float(scale_h)
            mod.pre_upsample_output_stride[2] *= float(scale_w)
            mod.pre_upsample_output_stride = torch.round(mod.pre_upsample_output_stride).to(torch.long)
            mod.pre_upsample_output_stride[0] = 1
            stats["pre_upsample_output_stride"] = mod.pre_upsample_output_stride
        stats.setdefault("post_upsample_output_stride", mod.output_stride)
        for key in (
            "scale_factor_hw",
            "pre_upsample_output_stride",
            "post_upsample_output_stride",
            "grad_lost",
            "side_aware_grad_lost",
            "backward_valid_lost",
            "upsample_forward_output_lost",
        ):
            if key in stats and hasattr(mod, key):
                setattr(mod, key, stats[key])
        if mod.mode == "bilinear" and "upsample_backward_input_lost" in stats:
            mod.upsample_backward_input_lost = stats["upsample_backward_input_lost"]
        else:
            mod.upsample_backward_input_lost = None
        geometry.module_stats[mod] = geometry.module_stats[module]
        del geometry.module_stats[module]
    return mod

def _convert_layer_scale(module, geometry, reducers):
    """Convert layer scaling while preserving its measured spatial geometry.

    Parameters
    ----------
    module : LayerScale
        Reference wrapper supplying the scale parameters.
    geometry : ModelTileGeometry
        Receives any measured loss and stride entry under the new key.
    reducers : list of ReducerAdapter
        Shared conversion accumulator, unused for layer scaling.

    Returns
    -------
    StreamingLayerScale
        Streaming scaling wrapper.
    """
    mod = StreamingLayerScale.from_layer_scale(module)
    if module in geometry.module_stats:
        stats = geometry.module_stats[module]
        if "grad_lost" in stats:
            mod.grad_lost = stats["grad_lost"]
        if "output_stride" in stats:
            mod.output_stride = stats["output_stride"]
        geometry.module_stats[mod] = stats
        del geometry.module_stats[module]
    return mod

def _convert_layer_norm(module, geometry, reducers):
    """Wrap channel normalization without independently converting its child.

    Parameters
    ----------
    module : ChannelLayerNorm
        Reference wrapper around torch.nn.LayerNorm.
    geometry : ModelTileGeometry
        Receives any measured loss and stride entry under the new key.
    reducers : list of ReducerAdapter
        Shared conversion accumulator, unused for channel normalization.

    Returns
    -------
    StreamingChannelLayerNorm
        Streaming wrapper with compatible norm.weight and norm.bias keys.
    """
    mod = StreamingChannelLayerNorm.from_channel_layer_norm(module)
    if module in geometry.module_stats:
        stats = geometry.module_stats[module]
        if "grad_lost" in stats:
            mod.grad_lost = stats["grad_lost"]
        if "output_stride" in stats:
            mod.output_stride = stats["output_stride"]
        geometry.module_stats[mod] = stats
        del geometry.module_stats[module]
    # ChannelLayerNorm and StreamingChannelLayerNorm both wrap a
    # torch.nn.LayerNorm child internally. Treat the wrapper as a leaf
    # while parent modules continue recursing so conversion preserves
    # compatible state-dict keys like ``norm.weight`` and ``norm.bias``.
    return mod

def _convert_additive_reducer(module, geometry, reducers):
    """Install and record the adapter for an additive reducer.

    Parameters
    ----------
    module : AdditiveReducer
        Reference reducer retained by the adapter.
    geometry : ModelTileGeometry
        Shared geometry, unchanged when wrapping a reducer.
    reducers : list of ReducerAdapter
        Accumulator to which the adapter is appended.

    Returns
    -------
    ReducerAdapter
        Installed wrapper used by the forward and backward tile traversals.
    """
    mod = ReducerAdapter(module)
    reducers.append(mod)
    return mod

def reset_converted_modules(module, geometry):
    """Restore reference layers, transferring their recorded geometry.

    Parameters
    ----------
    module : torch.nn.Module
        Root of the tree to reset. Child references may be replaced in place.
    geometry : ModelTileGeometry
        Mutable per-module statistics, rekeyed to the restored layers.

    Returns
    -------
    torch.nn.Module
        Restored root; wrapper types may produce a different root object.
    """
    mod, leaf = module, False
    for _, streaming_type, _, reset, _, leaf in _CONVERSION_RULES:
        if isinstance(module, streaming_type):
            mod = reset(module, geometry)
            break
    else:
        leaf = False
    if not leaf:
        for name, child in module.named_children():
            mod.add_module(name, reset_converted_modules(child, geometry))
    return mod


def _reset_conv(module, geometry):
    """Restore a reference convolution and rekey its measurements.

    Parameters
    ----------
    module : StreamingConv2d
        Streaming layer supplying parameters and fallback spatial geometry.
    geometry : ModelTileGeometry
        Receives the existing or recovered border losses and output stride
        under the reference module key.

    Returns
    -------
    torch.nn.Conv2d
        Reference convolution.
    """
    mod = module.to_torch_conv2d()
    if module not in geometry.module_stats:
        stats = {}
        stats["grad_lost"] = module.grad_lost
        stats["output_stride"] = module.output_stride
        geometry.module_stats[mod] = stats
    else:
        geometry.module_stats[mod] = geometry.module_stats[module]
        del geometry.module_stats[module]
    return mod

def _reset_neighborhood_attention(module, geometry):
    """Restore reference attention and retain its spatial support measurements.

    Parameters
    ----------
    module : StreamingNeighborhoodAttention2D
        Streaming wrapper supplying its reference layer and fallback support.
    geometry : ModelTileGeometry
        Receives existing statistics or a unit-stride entry derived from the
        wrapper's directional support.

    Returns
    -------
    NeighborhoodAttention2D
        Reference attention module, treated as a leaf during tree reset.
    """
    mod = module.to_reference()
    stats = geometry.module_stats.pop(module, None)
    if stats is None:
        stats = {
            "grad_lost": module.grad_lost,
            "output_stride": module.output_stride,
            "stride": torch.tensor([1, 1, 1]),
            "directional_spatial_support": module.directional_spatial_support,
        }
    geometry.module_stats[mod] = stats
    return mod

def _reset_upsample(module, geometry):
    """Restore reference interpolation and retain its replay geometry.

    Parameters
    ----------
    module : StreamingUpsample2d
        Streaming interpolation supplying attributes for missing statistics.
    geometry : ModelTileGeometry
        Receives the existing or recovered entry, including pre- and
        post-upsampling strides and mode-specific lost-region metadata.

    Returns
    -------
    torch.nn.Upsample
        Reference interpolation layer.
    """
    mod = module.to_torch_upsample()
    if module not in geometry.module_stats:
        stats = {}
        stats["grad_lost"] = module.grad_lost
        stats["pre_upsample_output_stride"] = module.pre_upsample_output_stride
        stats["output_stride"] = module.output_stride
        stats["post_upsample_output_stride"] = module.output_stride
        stats["backward_valid_lost"] = module.backward_valid_lost
        stats["upsample_backward_input_lost"] = module.upsample_backward_input_lost
        stats["upsample_forward_output_lost"] = module.upsample_forward_output_lost
        if module.scale_factor is not None:
            sf = module.scale_factor
            stats["scale_factor_hw"] = (
                (float(sf[-2]), float(sf[-1])) if isinstance(sf, tuple) else (float(sf), float(sf))
            )
        geometry.module_stats[mod] = stats
    else:
        geometry.module_stats[mod] = geometry.module_stats[module]
        del geometry.module_stats[module]
    return mod

def _reset_layer_scale(module, geometry):
    """Restore reference scaling and preserve the recorded tile extent.

    Parameters
    ----------
    module : StreamingLayerScale
        Streaming wrapper supplying scale parameters and fallback geometry.
    geometry : ModelTileGeometry
        Receives the original or recovered loss and stride statistics.

    Returns
    -------
    LayerScale
        Reference scaling layer.
    """
    mod = module.to_layer_scale()
    if module not in geometry.module_stats:
        stats = {}
        stats["grad_lost"] = module.grad_lost
        stats["output_stride"] = module.output_stride
        geometry.module_stats[mod] = stats
    else:
        geometry.module_stats[mod] = geometry.module_stats[module]
        del geometry.module_stats[module]
    return mod

def _reset_layer_norm(module, geometry):
    """Restore a reference channel normalization wrapper.

    Parameters
    ----------
    module : StreamingChannelLayerNorm
        Streaming wrapper supplying affine parameters and fallback geometry.
    geometry : ModelTileGeometry
        Receives the original or recovered loss and stride statistics.

    Returns
    -------
    ChannelLayerNorm
        Reference wrapper, with its normalization child preserved.
    """
    mod = module.to_channel_layer_norm()
    if module not in geometry.module_stats:
        stats = {}
        stats["grad_lost"] = module.grad_lost
        stats["output_stride"] = module.output_stride
        geometry.module_stats[mod] = stats
    else:
        geometry.module_stats[mod] = geometry.module_stats[module]
        del geometry.module_stats[module]
    return mod

def _reset_additive_reducer(module, geometry):
    """Extract the original reducer from its streaming adapter.

    Parameters
    ----------
    module : ReducerAdapter
        Adapter holding the caller's additive reducer.
    geometry : ModelTileGeometry
        Shared geometry, unchanged when unwrapping a reducer.

    Returns
    -------
    AdditiveReducer
        Original reducer instance.
    """
    return module.reducer

# Each source and streaming counterpart shares its conversion/reset rule.
# Leaf flags preserve wrapper-specific traversal in each direction.
_CONVERSION_RULES = (
    (torch.nn.Conv2d, StreamingConv2d, _convert_conv, _reset_conv, False, False),
    (NeighborhoodAttention2D, StreamingNeighborhoodAttention2D, _convert_neighborhood_attention, _reset_neighborhood_attention, True, True),
    (torch.nn.Upsample, StreamingUpsample2d, _convert_upsample, _reset_upsample, False, False),
    (LayerScale, StreamingLayerScale, _convert_layer_scale, _reset_layer_scale, True, False),
    (ChannelLayerNorm, StreamingChannelLayerNorm, _convert_layer_norm, _reset_layer_norm, True, False),
    (AdditiveReducer, ReducerAdapter, _convert_additive_reducer, _reset_additive_reducer, True, True),
)
