"""Immutable local tile declarations for analytical geometry providers."""

from dataclasses import astuple, dataclass, fields
from math import lcm


_PARAMETERS = {
    "identity": (),
    "merge": (),
    "window": ("kernel", "stride", "padding", "dilation"),
    "neighborhood": ("kernel", "dilation"),
    "nearest": ("scale",),
    "bilinear": ("scale",),
    "border": ("before", "after"),
}


def _pair(name, value):
    """Canonicalize spatial integers without coercing booleans or rounding."""
    if type(value) is int:
        value = (value, value)
    minimum = 0 if name in ("padding", "before", "after") else 1
    if (type(value) is not tuple or len(value) != 2
            or any(type(axis) is not int or axis < minimum for axis in value)):
        raise ValueError(f"{name} must be a plain integer or (height, width) pair with values >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class Stage:
    """One local operation with height-width parameters.

    Window kernel, stride, per-side padding and dilation count input grid
    positions. Scale counts output positions per input position. Before and
    after count unused output positions at the leading and trailing edges.
    """

    kind: str
    kernel: tuple[int, int] = (1, 1)
    stride: tuple[int, int] = (1, 1)
    padding: tuple[int, int] = (0, 0)
    dilation: tuple[int, int] = (1, 1)
    scale: tuple[int, int] = (1, 1)
    before: tuple[int, int] = (0, 0)
    after: tuple[int, int] = (0, 0)

    def __post_init__(self):
        if type(self.kind) is not str or self.kind not in _PARAMETERS:
            raise ValueError("Unknown tile stage kind")
        for field in fields(self):
            if field.name == "kind":
                continue
            pair = _pair(field.name, getattr(self, field.name))
            if field.name not in _PARAMETERS[self.kind] and pair != field.default:
                raise ValueError(f"{self.kind} does not accept {field.name}")
            object.__setattr__(self, field.name, pair)
        if self.kind == "neighborhood" and any(size % 2 == 0 for size in self.kernel):
            raise ValueError("Neighborhood kernel must be odd on both axes")


@dataclass(frozen=True, slots=True)
class TileRule:
    """Describe a nonempty sequence of spatial operations in forward order.

    Use a scalar integer for both axes or a pair in height-width order.
    Providers can embed the rule's fingerprint in their cache configuration.
    """

    stages: tuple[Stage, ...]
    input_minimum: tuple[int, int] = (1, 1)
    input_multiple: tuple[int, int] = (1, 1)

    def __post_init__(self):
        if (type(self.stages) is not tuple or not self.stages
                or any(type(stage) is not Stage for stage in self.stages)):
            raise ValueError("TileRule requires a nonempty tuple of Stage records")
        object.__setattr__(self, "input_minimum", _pair("input_minimum", self.input_minimum))
        object.__setattr__(self, "input_multiple", _pair("input_multiple", self.input_multiple))

    @classmethod
    def identity(cls):
        """Preserve the input grid and validity."""
        return cls((Stage("identity"),))

    @classmethod
    def merge(cls):
        """Combine aligned input grids with intersected validity."""
        return cls((Stage("merge"),))

    @classmethod
    def window(cls, kernel, stride=1, padding=0, dilation=1):
        """Declare a floor-mode window with symmetric padding per axis."""
        return cls((Stage("window", kernel=kernel, stride=stride, padding=padding, dilation=dilation),))

    @classmethod
    def neighborhood(cls, kernel, *, dilation=1):
        """Declare a centered odd window on each interleaved query grid.

        Each dilation residue needs a complete window at the physical edge.
        The interior radius counts the gaps between consecutive taps.
        """
        return cls((Stage("neighborhood", kernel=kernel, dilation=dilation),))

    @classmethod
    def upsample(cls, scale, *, bilinear=False):
        """Declare integer nearest or bilinear upsampling along each axis."""
        if type(bilinear) is not bool:
            raise ValueError("bilinear must be a boolean")
        return cls((Stage("bilinear" if bilinear else "nearest", scale=scale),))

    @classmethod
    def border(cls, before=0, after=0):
        """Add unused output cells before (top, left) and after (bottom, right)."""
        return cls((Stage("border", before=before, after=after),))

    def then(self, other: "TileRule") -> "TileRule":
        """Append all stages of another rule in forward order."""
        if type(other) is not TileRule:
            raise TypeError("then expects a TileRule")
        return TileRule(self.stages + other.stages,
                        tuple(max(a, b) for a, b in zip(self.input_minimum, other.input_minimum)),
                        tuple(lcm(a, b) for a, b in zip(self.input_multiple, other.input_multiple)))

    def with_input_constraints(self, minimum=1, multiple=1):
        """Add exact independent constraints in original input-tile pixels.

        Providers must prove these constraints are necessary and sufficient
        in addition to the declared stages, for every legal tile extent.
        They do not constrain replay origins or intermediate grid sizes.
        """
        return self.then(TileRule((Stage("identity"),), _pair("input_minimum", minimum),
                                  _pair("input_multiple", multiple)))

    def fingerprint(self) -> tuple:
        """Return a versioned tuple of ordered stage data for cache identity."""
        return ("TileRule", 2, tuple(astuple(stage) for stage in self.stages),
                self.input_minimum, self.input_multiple)
