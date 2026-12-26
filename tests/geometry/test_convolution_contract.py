"""Data-only convolution geometry contracts."""

from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.rules import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def call(grid, **changes):
    values = dict(kernel_size=(4, 2), stride=(2, 3), padding=(1, 2),
                  dilation=(1, 3), padding_mode="zeros", out_channels=7)
    values.update(changes)
    return OperatorContext("conv", "conv_1", (Operand("x"),), (),
                           (SpatialOperand("x", grid),), SimpleNamespace(**values))


def test_odd_rectangle_phase_and_input_relative_dependency():
    grid = Spatial(17, 23, 3, (2, 3), (1, 2), Lost(1, 2, 3, 4))
    context = call(grid)
    provider = ConvolutionGeometry()
    result = provider.forward(context)
    assert result.output == Spatial(8, 8, 7, (4, 9), (3, -1), Lost(1, 2, 2, 2))
    assert result.size_metadata == ((4, 2), (2, 3), (1, 2), (1, 3), (2, 3))
    assert result.alignment == (4, 9)
    assert provider.backward(context, result, result.output.lost).dependencies[0].lost == Lost(1, 4, 4, 6)
    assert provider.output_size(((19, 25),), result.size_metadata) == (9, 9)


def test_empty_interior_reports_call():
    grid = Spatial(5, 5, 3, (1, 1), (0, 0), Lost(2, 2, 2, 2))
    with pytest.raises(UnsupportedGeometryError, match="conv_1.*empty valid interior"):
        ConvolutionGeometry().forward(call(grid, kernel_size=3, stride=1, padding=1, dilation=1))


@pytest.mark.parametrize("changes", [dict(padding="same"), dict(padding_mode="reflect")])
def test_unsupported_padding_reports_call(changes):
    grid = Spatial(17, 23, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    with pytest.raises(UnsupportedGeometryError, match="conv_1.*padding"):
        ConvolutionGeometry().forward(call(grid, **changes))
