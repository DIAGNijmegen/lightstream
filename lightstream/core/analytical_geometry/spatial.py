"""Spatial interval rules for local operators."""

from dataclasses import dataclass, replace

from lightstream.core.geometry import Lost


class _OmittedPhase(tuple):
    """Legacy default, numerically zero until resolved at a provider boundary."""


_OMITTED_PHASE = _OmittedPhase((0, 0))


@dataclass(frozen=True)
class Spatial:
    """Describe a feature grid and the invalid border on that grid.

    Origins use twice the input-pixel coordinate, allowing half-pixel centers
    to be represented exactly with integers. Phase tracks whole-cell lattice
    shifts separately, in doubled input-pixel coordinates. Stride-one windows
    retain half-cell displacement. Unpadded even windows spanning one stride
    block preserve the incoming phase and record the center in the origin.
    """

    height: int
    width: int
    channels: int
    stride: tuple
    origin: tuple
    lost: Lost
    layout: str = "NCHW"
    resampled: bool = False
    phase: tuple = _OMITTED_PHASE


def pair(value):
    """Convert a scalar spatial parameter to a height-width pair."""
    return value if isinstance(value, tuple) else (value, value)
