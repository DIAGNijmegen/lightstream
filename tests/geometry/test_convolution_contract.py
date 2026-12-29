"""Data-only convolution geometry contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.spatial import Spatial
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
    assert result.output == Spatial(8, 8, 7, (4, 9), (3, -1), Lost(1, 2, 2, 2), phase=(0, -6))
    assert result.size_metadata == ((4, 2), (2, 3), (1, 2), (1, 3), (2, 3))
    assert result.alignment == (4, 9)
    assert provider.backward(context, result, result.output.lost).dependencies[0].lost == Lost(1, 4, 4, 6)
    assert provider.output_size(((19, 25),), result.size_metadata) == (9, 9)


def test_empty_interior_reports_call():
    grid = Spatial(5, 5, 3, (1, 1), (0, 0), Lost(2, 2, 2, 2))
    with pytest.raises(UnsupportedGeometryError, match="conv_1.*empty valid interior") as error:
        ConvolutionGeometry().forward(call(grid, kernel_size=3, stride=1, padding=1, dilation=1))
    assert all(value in str(error.value) for value in ("input 5x5 invalid", "output 5x5 invalid", "top:2.0", "top:3.0"))


@pytest.mark.parametrize("changes", [dict(padding="same"), dict(padding_mode="reflect")])
def test_unsupported_padding_reports_call(changes):
    grid = Spatial(17, 23, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    with pytest.raises(UnsupportedGeometryError, match="conv_1.*padding"):
        ConvolutionGeometry().forward(call(grid, **changes))


@pytest.mark.parametrize("args,kwargs", [
    ((Operand("x"), 4), ()),
    ((Operand("x"),), (("input", Operand("x")),)),
    ((Operand("x"),), (("other", 1),)),
    ((), (("input", Operand("x")), ("input", Operand("x")))),
    ((), ()),
])
def test_invalid_call_schema_is_rejected(args, kwargs):
    grid = Spatial(17, 23, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    with pytest.raises(UnsupportedGeometryError, match="conv_1.*exactly one spatial input"):
        ConvolutionGeometry().forward(replace(call(grid), args=args, kwargs=kwargs))


def test_keyword_input_is_supported():
    grid = Spatial(17, 23, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    context = replace(call(grid), args=(), kwargs=(("input", Operand("x")),))
    assert ConvolutionGeometry().forward(context).output.height == 8


@pytest.mark.parametrize("changes,field", [
    (dict(stride=0), "stride"),
    (dict(stride=(1, 2, 3)), "stride"),
    (dict(kernel_size=(3,)), "kernel"),
    (dict(dilation=(1, -1)), "dilation"),
    (dict(padding=(0, 1.5)), "padding"),
])
def test_invalid_window_parameters_are_actionable(changes, field):
    grid = Spatial(17, 23, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    with pytest.raises(UnsupportedGeometryError, match=f"conv_1.*{field}"):
        ConvolutionGeometry().forward(call(grid, **changes))
