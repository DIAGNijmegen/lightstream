"""Local, stateless operator geometry contracts.

Providers receive one context per call, never FX nodes or traversal state.
Argument trees contain ordinary constants and Operand references; repeated
references retain their occurrence while sharing a stable binding ID.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from lightstream.core.geometry import Lost
from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.spatial import Spatial


@dataclass(frozen=True)
class Operand:
    """Reference a spatial binding by its call-local, stable identifier."""

    binding_id: str


@dataclass(frozen=True)
class SpatialOperand:
    """Bind an operand identifier to its input grid."""

    binding_id: str
    grid: Spatial


@dataclass(frozen=True)
class OperatorContext:
    """Describe one resolved invocation, independent of graph representation.

    ``args`` and ``kwargs`` preserve positional and keyword structure, including
    constants and Operand references. Configuration belongs to this call;
    ``call_id`` distinguishes invocations of a shared target. Bindings contain
    only spatial inputs, so constants never receive backward dependencies.
    """

    target: str
    call_id: str
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...]
    operands: tuple[SpatialOperand, ...]
    configuration: Any = None

    def resolve(self, value: Any) -> SpatialOperand | None:
        """Resolve an operand reference; constants have no spatial binding."""
        if not isinstance(value, Operand):
            return None
        matches = tuple(item for item in self.operands if item.binding_id == value.binding_id)
        if len(matches) != 1:
            raise UnsupportedGeometryError(
                self.target, self.call_id,
                f"operand {value.binding_id!r} must have exactly one spatial binding",
                "supply a unique binding for each spatial operand",
            )
        return matches[0]


@dataclass(frozen=True)
class ForwardGeometry:
    """Output grid, local size metadata and input-pixel alignment requirements.

    Grid borders are positions on that grid. Alignment is a height-width pair
    in input pixels. Metadata uses T06 data values: None, bool, int, float, str, or nested tuples of those values;
    the provider interprets it when evaluating output_size after preparation.
    """

    output: Spatial
    size_metadata: Any = None
    alignment: tuple[int, int] = (1, 1)


@dataclass(frozen=True)
class OperandDependency:
    """Bind unused input-grid borders to one spatial operand."""

    binding_id: str
    lost: Lost


@dataclass(frozen=True)
class BackwardGeometry:
    """Dependencies for the spatial input bindings of one invocation."""

    dependencies: tuple[OperandDependency, ...]


class GeometryOperator(ABC):
    """Configurable provider with no per-analysis mutable state.

    Providers may retain configuration but must not retain contexts or results.
    A size formula consumes only input sizes and forward metadata, so its data
    can survive a cache round trip without engine-specific formula branches.
    """

    def tile_rule(self, call):
        """Describe spatial sizing from a bound call, before tile dimensions exist.

        Use only static configuration. Return an immutable TileRule. Operators
        implementing concrete geometry alone cannot certify a global minimum.
        """
        raise UnsupportedGeometryError(
            call.target, call.call_id, "missing analytical tile_rule",
            "declare tile_rule(call) using the analytical sizing primitives",
        )

    @abstractmethod
    def forward(self, context: OperatorContext) -> ForwardGeometry:
        """Calculate local output geometry for one call."""

    @abstractmethod
    def backward(self, context: OperatorContext, forward: ForwardGeometry,
                 output_lost: Lost) -> BackwardGeometry:
        """Map output-grid lost borders to spatial input dependencies."""

    def output_size(self, input_sizes: tuple[tuple[int, int], ...],
                    metadata: Any) -> tuple[int, int]:
        """Return unchanged dimensions for a unary pointwise operation."""
        if len(input_sizes) != 1:
            raise ValueError("Default output_size requires one spatial input")
        return input_sizes[0]
