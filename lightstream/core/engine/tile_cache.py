"""Serialize and reload versioned measured geometry for a compatible model.

The cache stores measured geometry and its format version, not a model parameter snapshot.
"""

from lightstream.core.legacy_tile_schema import LEGACY_TILE_CACHE_VERSION

from ._shared import (MappingProxyType)

CACHE_VERSION = LEGACY_TILE_CACHE_VERSION


def is_compatible(state):
    """Whether cached geometry matches the current engine contract."""
    return isinstance(state, dict) and state.get("engine_cache_version") == CACHE_VERSION


def is_valid(state, model=None, required_names=()):
    """Check required geometry before attempting a cache-only installation."""
    import torch
    from lightstream.core.geometry import Lost
    if not is_compatible(state):
        return False
    try:
        stats = state["net_stats"]
        stride = state["output_stride"]
        shape = state["tile_output_shape"]
        if not isinstance(stats, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in stats.items()):
            return False
        if not isinstance(stride, torch.Tensor) or stride.numel() < 3 or not bool((stride[-2:] > 0).all()):
            return False
        if not isinstance(shape, (tuple, list, torch.Size)) or len(shape) < 2:
            return False
        if not all(isinstance(state[k], Lost) for k in ("tile_output_lost", "tile_gradient_lost")):
            return False
        strides = state.get("output_stride_per_output", [stride])
        shapes = state.get("tile_output_shapes", [shape])
        losses = state.get("tile_output_lost_all", [state["tile_output_lost"]])
        if not strides or len(strides) != len(shapes) or len(strides) != len(losses):
            return False
        if not all(isinstance(s, torch.Tensor) and s.numel() >= 3 and bool((s[-2:] > 0).all()) for s in strides):
            return False
        if not all(isinstance(s, (tuple, list, torch.Size)) and len(s) >= 2 for s in shapes):
            return False
        if not all(isinstance(loss, Lost) for loss in losses):
            return False
        if not set(required_names).issubset(stats):
            return False
        if model is not None:
            for name, module in model.named_modules():
                if name not in stats:
                    continue
                entry = stats[name]
                if isinstance(module, torch.nn.Conv2d):
                    if not isinstance(entry.get("grad_lost"), Lost):
                        return False
                if name in required_names or isinstance(module, torch.nn.Conv2d):
                    layer_stride = entry.get("output_stride")
                    if (not isinstance(layer_stride, torch.Tensor) or layer_stride.numel() < 3
                            or not bool((layer_stride[-2:] > 0).all())):
                        return False
                    if not isinstance(entry.get("lost"), Lost):
                        return False
        return True
    except (KeyError, TypeError, ValueError, RuntimeError, IndexError):
        return False

def get_tile_cache(engine):
    """Build a versioned cache of measured geometry keyed by module name.

    Parameters
    ----------
    engine : StreamingEngine
        Engine whose state is read or updated.
    """
    named_stats = {"engine_cache_version": CACHE_VERSION, "net_stats": {}}
    for name, module in engine.stream_module.named_modules():
        if module in engine.geometry.module_stats:
            named_stats["net_stats"][name] = engine.geometry.module_stats[module]
    named_stats["output_stride"] = engine.geometry.output_stride
    named_stats["tile_output_lost"] = engine.geometry.tile_output_lost  # type:ignore
    named_stats["tile_output_lost_all"] = engine.geometry.tile_output_lost_all  # type:ignore
    named_stats["tile_gradient_lost"] = engine.geometry.tile_gradient_lost  # type:ignore
    named_stats["tile_output_shape"] = engine.geometry.tile_output_shape  # type:ignore
    named_stats["tile_output_shapes"] = engine.geometry.tile_output_shapes  # type:ignore
    named_stats["output_stride_per_output"] = engine.geometry.output_stride_per_output  # type:ignore
    named_stats["required_input_alignment"] = engine.required_input_alignment
    if engine.geometry.requires_aligned_input:
        named_stats["requires_aligned_input"] = True
    named_stats["output_metadata"] = [dict(entry) for entry in engine.geometry.output_metadata]
    named_stats["output_size_transforms_per_output"] = engine.geometry.output_size_transforms_per_output
    named_stats["output_spec"] = engine.geometry.output_spec
    return named_stats


def load_tile_cache(engine, state):
    """Load a compatible geometry cache and enable converted streaming layers.

    Parameters
    ----------
    engine : StreamingEngine
        Engine whose state is read or updated.
    state : dict
        Versioned cached geometry.
    """
    if not is_compatible(state):
        raise ValueError("Incompatible streaming engine tile cache; remeasure geometry")
    engine.disable()

    engine.geometry.output_stride = state["output_stride"]
    engine.geometry.tile_output_lost = state["tile_output_lost"]
    engine.geometry.tile_output_lost_all = state.get("tile_output_lost_all", [engine.geometry.tile_output_lost])
    engine.geometry.tile_gradient_lost = state["tile_gradient_lost"]
    engine.geometry.tile_output_shape = state["tile_output_shape"]
    engine.geometry.tile_output_shapes = state.get("tile_output_shapes", [engine.geometry.tile_output_shape])
    engine.geometry.output_stride_per_output = state.get("output_stride_per_output", [engine.geometry.output_stride])
    engine.geometry.output_size_transforms_per_output = state.get("output_size_transforms_per_output")
    engine.geometry.requires_aligned_input = state.get("requires_aligned_input", False)
    engine.geometry.base_output_stride = engine.geometry.output_stride_per_output[0].clone()
    for stride in engine.geometry.output_stride_per_output[1:]:
        engine.geometry.base_output_stride[1] = min(int(engine.geometry.base_output_stride[1]), int(stride[1]))
        engine.geometry.base_output_stride[2] = min(int(engine.geometry.base_output_stride[2]), int(stride[2]))
    engine.geometry.output_spec = state.get("output_spec", ("tensor", None))

    for name, module in engine.stream_module.named_modules():
        if name in state["net_stats"]:
            engine.geometry.module_stats[module] = state["net_stats"][name]

    cached_alignment = state.get("required_input_alignment")
    engine.geometry.required_input_alignment = (
        tuple(int(value) for value in cached_alignment)
        if cached_alignment is not None
        else engine._compute_internal_alignment()
    )
    cached_metadata = state.get("output_metadata")
    if cached_metadata is None:
        cached_metadata = [
            {
                "path": "output" if len(engine.geometry.output_stride_per_output) == 1 else f"[{index}]",
                "stride": tuple(int(value) for value in stride[-2:]),
                "shape": tuple(int(value) for value in engine.geometry.tile_output_shapes[index]),
            }
            for index, stride in enumerate(engine.geometry.output_stride_per_output)
        ]
    engine.geometry.output_metadata = tuple(MappingProxyType(dict(entry)) for entry in cached_metadata)

    engine.enable()
