"""Bind validated analytical geometry to the tiled engine without image probes.

The static plan stays independent of module identity. Only this installation
holds live providers, adapters, and native modules for reversible conversion.
"""

from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType

import torch

from lightstream.core.analytical_geometry.operators.base import ForwardGeometry
from lightstream.core.geometry import Lost
from lightstream.core.layers import (
    StreamingChannelLayerNorm, StreamingConv2d, StreamingLayerScale,
    StreamingNeighborhoodAttention2D, StreamingUpsample2d,
)
from lightstream.core.reducers.adapter import ReducerAdapter
from .model_tile_geometry import ModelTileGeometry
from .preparation import InstallationTransaction


@dataclass(frozen=True)
class _UpsampleBinding:
    """Supply replay losses in input-grid positions separately from output support."""

    forward: ForwardGeometry
    backward_valid_lost: Lost
    upsample_backward_input_lost: Lost


def _bindings(trace, geometry):
    """Match specialized calls by FX ID, including reducers without output grids."""
    records = {record.call_id: record for record in geometry.calls}
    bindings = {}
    for call in trace.calls:
        layer = call.registration.streaming_layer
        if call.kind != "call_module" or layer is None:
            continue
        if layer is ReducerAdapter:
            # Reducers are terminal and consume one or more spatial payloads.
            bindings[call.call_id] = None
            continue
        record = records[call.call_id]
        fields = dict(record.metadata)
        if "dependency_loss" not in fields:
            raise ValueError(f"{call.call_id}: specialized call has no replay dependency. "
                             "Connect the result to an output or remove the unused call.")
        forward = ForwardGeometry(record.output, fields["size_metadata"], fields["alignment"])
        if layer is StreamingNeighborhoodAttention2D:
            bindings[call.call_id] = {
                "grad_lost": Lost(*fields["dependency_loss"]),
                "output_stride": torch.tensor((1, *record.output.stride)),
            }
        elif layer is StreamingUpsample2d:
            (_, border), = fields["operand_dependencies"]
            bindings[call.call_id] = _UpsampleBinding(forward, Lost(*border), Lost(*border))
        else:
            bindings[call.call_id] = forward
    return bindings


def _bind_replay_layers(transaction, geometry):
    """Attach replay borders to installed layers in their own feature grids."""
    calls = {call.call_id: call for call in transaction.trace.calls}
    for record in geometry.calls:
        call = calls[record.call_id]
        if call.kind != "call_module" or call.registration.streaming_layer not in (
            StreamingConv2d, StreamingChannelLayerNorm, StreamingLayerScale, StreamingUpsample2d,
        ):
            continue
        opaque_root = (
            call.target == "root" and transaction.trace.graph.get_submodule(call.target) is transaction.original
        )
        if opaque_root:
            layer = transaction.root
        else:
            layer = transaction.root.get_submodule(call.target)
        layer.grad_lost = Lost(*dict(record.metadata)["dependency_loss"])
        # Convolution and interpolation install their own distinct strides.
        # Pointwise normalization and scaling preserve the output grid.
        if isinstance(layer, (StreamingChannelLayerNorm, StreamingLayerScale)):
            layer.output_stride = torch.tensor((1, *record.output.stride))


def _tile_geometry(geometry, trace):
    """Project internal grids and the public structure into tile assembly fields."""
    grids = geometry.output_grids
    shapes = [torch.Size((1, grid.channels, grid.height, grid.width)) for grid in grids]
    strides = [torch.tensor((1, *grid.stride)) for grid in grids]
    borders = [grid.lost for grid in grids]
    for group in geometry.reducer_groups:
        if len(group) == 1:
            continue
        # A reducer position is usable only when every payload is valid.
        common = Lost(
            max(borders[index].top for index in group),
            max(borders[index].left for index in group),
            max(borders[index].bottom for index in group),
            max(borders[index].right for index in group),
        )
        for index in group:
            borders[index] = common
    metadata = tuple(
        MappingProxyType({"path": path, "stride": grid.stride, "shape": tuple(shape)})
        for path, grid, shape in zip(geometry.output_paths, grids, shapes)
    )
    min_height_stride = min(grid.stride[0] for grid in grids)
    min_width_stride = min(grid.stride[1] for grid in grids)
    # Single-head replay uses the gap between the input extent and the
    # ownership step. The dependency envelope may span the entire input.
    source, = geometry.input_grids
    step_height, step_width = geometry.safe_step
    replay_border = Lost(
        0, 0, max(0, source.height - step_height), max(0, source.width - step_width),
    )
    return ModelTileGeometry(
        tile_output_shape=shapes[0],
        tile_output_shapes=shapes,
        tile_output_lost=borders[0],
        tile_output_lost_all=borders,
        tile_gradient_lost=replay_border,
        output_stride=strides[0],
        base_output_stride=torch.tensor((1, min_height_stride, min_width_stride)),
        output_stride_per_output=strides,
        output_metadata=metadata,
        required_input_alignment=geometry.required_input_alignment,
        requires_aligned_input=any(record.output.resampled for record in geometry.calls),
        output_spec=trace.output_spec,
    )


def configure_analytical(engine, trace, bound, cache):
    """Attach one validated plan and keep the live binding out of the cache."""
    geometry = bound.geometry
    source, = geometry.input_grids
    if (source.channels, source.height, source.width) != engine.tile_shape[1:]:
        raise ValueError("Analytical input grid disagrees with engine tile shape")
    if geometry.safe_step is None or geometry.input_dependency is None:
        raise ValueError("Analytical installation requires a finalized replay plan")
    if geometry.output_paths != trace.paths or geometry.reducer_groups != trace.head_groups:
        raise ValueError("Analytical outputs disagree with the resolved trace")
    engine.analytical_plan = bound
    engine.analytical_trace = trace
    engine.analytical_cache = deepcopy(cache)
    engine.geometry = _tile_geometry(geometry, trace)
    install_analytical(engine)


def install_analytical(engine):
    """Install once, undoing layer and hook changes on any subsequent failure."""
    if engine._analytical_installation is not None:
        return
    trace = engine.analytical_trace
    geometry = engine.analytical_plan.geometry
    transaction = InstallationTransaction(engine.stream_module, trace, _bindings(trace, geometry))
    root = transaction.install()
    engine._analytical_installation = transaction
    try:
        engine.stream_module = root
        engine.analytical_outputs = transaction.bindings_for_outputs()
        engine._streaming_reducers = [
            adapter for _, adapter, _, _ in engine.analytical_outputs if adapter is not None
        ]
        _bind_replay_layers(transaction, geometry)
        # A removable PyTorch handle leaves the hook-kind marker set. The
        # specialized convolution copies that marker back on restoration.
        if engine.gather_input_gradient:
            engine._saliency_hook_modes = {
                module: module._is_full_backward_hook for module in root.modules()
                if isinstance(module, StreamingConv2d) and module.in_channels == 3
            }
        engine._register_input_saliency_hook()
    except BaseException:
        engine.restore_analytical()
        raise
