"""Inactive transactional installation for resolved analytical calls.

Call-local bindings are supplied by the caller; this module does not trace,
compute geometry, or activate the public engine. Each replacement is created
before any model registration is changed.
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

from .model_tile_geometry import ModelTileGeometry
from torch import nn
from torch.fx import Node

from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.reducers.adapter import ReducerAdapter


def _paths(root):
    """List all registered paths, including aliases, while rejecting cycles."""
    result = []

    def visit(module, path, ancestors):
        if id(module) in ancestors:
            raise ValueError(f"Cyclic module registration at {path or '<root>'}")
        result.append((path, module))
        for name, child in module._modules.items():
            if child is not None:
                visit(child, f"{path}.{name}" if path else name, ancestors | {id(module)})

    visit(root, "", set())
    return result


def _snapshot(paths):
    """Capture module attributes and mutable registration dictionaries."""
    snapshots = []
    seen = set()
    for _, module in paths:
        if id(module) in seen:
            continue
        seen.add(id(module))
        attrs = module.__dict__.copy()
        mutable = [(value, value.copy()) for value in attrs.values()
                   if isinstance(value, (dict, set))]
        snapshots.append((module, attrs, mutable))
    return snapshots


def _recover(snapshots):
    """Restore module attributes without replacing existing hook dictionaries."""
    for module, attrs, mutable in snapshots:
        for original, contents in mutable:
            original.clear()
            original.update(contents)
        module.__dict__.clear()
        module.__dict__.update(attrs)

def _parent(root, path):
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent._modules[part]
    return parent, parts[-1]


class InstallationTransaction:
    """Install resolved specialized layers atomically and restore them later.

    ``bindings`` maps call IDs to the exact geometry objects expected by each
    layer. Shared registrations require the same layer and binding object;
    equality of arbitrary geometry objects is not assumed to be safe. A
    synthetic opaque-root call named ``root`` resolves to the model itself.
    Callers must use the root returned by each operation. Providers must not
    mutate tensor contents or external state during construction; such effects
    cannot be rolled back by this registration transaction.
    """

    def __init__(self, model, trace, bindings):
        self.original = model
        self.trace = trace
        self.bindings = bindings
        self.root = model
        self._installed = False
        self._changes = []

    def install(self):
        """Preflight aliases, construct replacements, then commit registrations."""
        if self._installed:
            raise RuntimeError("layers are already installed")
        paths = _paths(self.original)
        by_path = dict(paths)
        requirements = {}
        for call in self.trace.calls:
            layer_type = call.registration.streaming_layer
            if call.kind == "call_module" and self.trace.graph is not None:
                try:
                    traced = self.trace.graph.get_submodule(call.target)
                except AttributeError as error:
                    raise ValueError(f"Stale traced module path {call.target!r}") from error
                actual = by_path.get(call.target)
                if traced is not actual and not (call.target == "root" and traced is self.original):
                    raise ValueError(f"Stale traced module identity at {call.target!r}")
            if call.kind != "call_module" or layer_type is None:
                continue
            path = call.target
            if (path == "root" and self.trace.graph is not None
                    and self.trace.graph.get_submodule(path) is self.original):
                path = ""
            if path not in by_path:
                raise ValueError(f"Resolved module path {path!r} is not registered")
            if call.call_id not in self.bindings:
                raise ValueError(f"Missing installation binding for {call.call_id}")
            module = by_path[path]
            binding = self.bindings[call.call_id]
            previous = requirements.get(id(module))
            if previous is not None and (previous[1] is not layer_type or previous[2] is not binding):
                raise ValueError(f"Conflicting installation requirements for alias at {path or '<root>'}")
            requirements[id(module)] = (module, layer_type, binding)
        # Installing both an ancestor and descendant would make traversal order
        # change ownership of the descendant. Reject before constructing layers.
        selected = {path for path, module in paths if id(module) in requirements}
        for path in selected:
            if any(path != other and (not other or path.startswith(other + ".")) for other in selected):
                raise ValueError(f"Overlapping specialized module paths at {path}")
        replacements = {}
        snapshots = _snapshot(paths)
        try:
            for key, (module, layer_type, binding) in requirements.items():
                replacement = layer_type.from_reference(module, binding)
                if not isinstance(replacement, nn.Module):
                    raise TypeError("from_reference must return an nn.Module")
                replacements[key] = replacement
        except BaseException:
            _recover(snapshots)
            raise
        changes = []
        try:
            for path, module in paths:
                if id(module) not in replacements:
                    continue
                replacement = replacements[id(module)]
                if not path:
                    self.root = replacement
                else:
                    parent, name = _parent(self.original, path)
                    changes.append((parent, name, module, replacement))
                    parent._modules[name] = replacement
        except BaseException:
            for parent, name, module, _ in reversed(changes):
                parent._modules[name] = module
            self.root = self.original
            _recover(snapshots)
            raise
        self._changes = changes
        self._snapshots = snapshots
        self._installed = True
        return self.root

    def bindings_for_outputs(self):
        """Return public output paths, adapters and ordered payload bindings.

        Dense outputs have no adapter. Repeated head identifiers remain
        repeated; groups refer to the public order, not registration order.
        """
        if not self._installed:
            raise RuntimeError("layers are not installed")
        output = next(node for node in self.trace.graph.graph.nodes if node.op == "output")
        leaves, _, public_paths = _flatten_output_structure(output.args[0], include_paths=True, leaf_type=Node)
        if len(leaves) != len(self.trace.head_groups):
            raise ValueError("trace output groups do not match public outputs")
        indices = tuple(index for group in self.trace.head_groups for index in group)
        if (len(self.trace.paths) != len(self.trace.heads) or
                indices != tuple(range(len(self.trace.heads)))):
            raise ValueError("trace output groups must partition heads in order")
        records = []
        seen_adapters = set()
        for leaf, path, group in zip(leaves, public_paths, self.trace.head_groups):
            adapter = None
            if leaf.op == "call_module":
                target = str(leaf.target)
                # FX wraps opaque roots even when no replacement is needed.
                # A child genuinely named "root" still resolves on its parent.
                opaque_root = (
                    target == "root" and self.trace.graph.get_submodule(target) is self.original
                )
                candidate = self.root if opaque_root else self.root.get_submodule(target)
                if isinstance(candidate, ReducerAdapter):
                    adapter = candidate
            expected = tuple(value.name for value in leaf.args) if adapter is not None else (leaf.name,)
            actual = tuple(self.trace.heads[index] for index in group)
            if expected != actual:
                raise ValueError(f"trace payload mapping disagrees at {path}")
            expected_paths = (path,) if len(group) == 1 else tuple(f"{path}[{i}]" for i in range(len(group)))
            if tuple(self.trace.paths[index] for index in group) != expected_paths:
                raise ValueError(f"trace payload paths disagree at {path}")
            if adapter is not None:
                if id(adapter) in seen_adapters:
                    raise ValueError(f"reducer occurs more than once at {path}")
                seen_adapters.add(id(adapter))
            records.append((path, adapter, actual,
                            tuple(self.trace.paths[index] for index in group)))
        return tuple(records)

    def restore(self):
        """Restore original registrations and retain current specialized state."""
        if not self._installed:
            raise RuntimeError("layers are not installed")
        replacements = {}
        for parent, name, original, replacement in self._changes:
            replacements[id(replacement)] = (replacement, original)
        if self.root is not self.original:
            replacements[id(self.root)] = (self.root, self.original)
        try:
            for replacement, original in replacements.values():
                if replacement is not original and replacement.to_reference() is not original:
                    raise ValueError("to_reference must restore the original module object")
        except BaseException:
            _recover(self._snapshots)
            raise
        finally:
            for parent, name, original, _ in reversed(self._changes):
                parent._modules[name] = original
            self.root = self.original
            self._changes = []
            self._snapshots = []
            self._installed = False
        return self.root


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
