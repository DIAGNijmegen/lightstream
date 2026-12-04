"""Serialize and reload versioned measured geometry for a compatible model.

The cache stores measured geometry and its format version, not a model parameter snapshot.
"""

from ._shared import (MappingProxyType)

CACHE_VERSION = 2


def is_compatible(state):
    """Whether cached geometry matches the current engine contract."""
    return isinstance(state, dict) and state.get("engine_cache_version") == CACHE_VERSION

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
