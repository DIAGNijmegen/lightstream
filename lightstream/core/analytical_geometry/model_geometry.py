"""Static, image-independent descriptions of model tile geometry.

These data containers define the boundary for later analytical propagation;
they do not trace a model or evaluate an image size. Runtime bindings, images,
callbacks, activations and gradients belong to the engine, not this plan.
"""

from dataclasses import dataclass, replace
from typing import Any

from lightstream.core.geometry import Lost

from .spatial import Spatial


def _require_data(value):
    """Reject live objects in extensible plan metadata and transforms."""
    if value is None or type(value) in (bool, int, float, str):
        return
    if type(value) is tuple:
        for item in value:
            _require_data(item)
        return
    raise TypeError("Geometry metadata must contain only data values")


def _freeze_output_spec(value):
    """Snapshot the existing output specification's nested lists as tuples."""
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_output_spec(item) for item in value)
    _require_data(value)
    return value


def _snapshot_grid(grid):
    """Copy mutable border data without changing the shared Spatial API."""
    lost = grid.lost
    return replace(grid, lost=Lost(lost.top, lost.left, lost.bottom, lost.right))

# The analytical rules and this plan share the same grid representation.
# Retain a descriptive alias for consumers of the static plan.
GridGeometry = Spatial

@dataclass(frozen=True)
class CallGeometry:
    """Geometry of one operator invocation, identified independently of its module.

    ``call_id`` identifies the graph call site; repeated calls of the same
    ``target`` must have distinct IDs. Input and output strides are obtained
    from their respective grids, in input pixels per grid position. Grid
    extents and lost borders use positions on that grid, and origins use
    twice input-pixel coordinates. Convolution replay uses the input grid
    stride.
    """

    call_id: str
    target: str
    inputs: tuple[GridGeometry, ...]
    output: GridGeometry
    metadata: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(_snapshot_grid(grid) for grid in self.inputs))
        object.__setattr__(self, "output", _snapshot_grid(self.output))
        _require_data(self.metadata)


@dataclass(frozen=True)
class ModelGeometry:
    """Static geometry for a model and configured tile, reusable across images.

    Calls and grids are in graph order. Output paths identify public outputs;
    reducer groups contain indices into internal spatial heads. Transforms are
    data for later size evaluation. Alignment, minimum tile size and safe step
    are height-width pairs in input pixels. No image dimensions or run state
    are required to construct this plan. Propagation and size evaluation are
    supplied by later analytical work.
    """

    calls: tuple[CallGeometry, ...]
    input_grids: tuple[GridGeometry, ...]
    output_grids: tuple[GridGeometry, ...]
    output_paths: tuple[str, ...]
    output_spec: tuple
    reducer_groups: tuple[tuple[int, ...], ...] = ()
    output_size_transforms: tuple[tuple[Any, ...], ...] = ()
    minimum_tile_size: tuple[int, int] | None = None
    required_input_alignment: tuple[int, int] = (1, 1)
    safe_step: tuple[int, int] | None = None
    input_dependency: tuple[str, tuple[int, int, int, int]] | None = None

    def __post_init__(self):
        object.__setattr__(self, "input_grids", tuple(_snapshot_grid(grid) for grid in self.input_grids))
        object.__setattr__(self, "output_grids", tuple(_snapshot_grid(grid) for grid in self.output_grids))
        call_ids = tuple(call.call_id for call in self.calls)
        if len(set(call_ids)) != len(call_ids):
            raise ValueError("Geometry call IDs must be unique")
        object.__setattr__(self, "output_spec", _freeze_output_spec(self.output_spec))
        _require_data(self.output_size_transforms)
        _require_data(self.input_dependency)
