"""Data-only pooling provider checks."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.pooling import PoolingGeometry
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def context(**changes):
    values = dict(kernel_size=(2, 3), stride=None, padding=0, dilation=1,
                  ceil_mode=False, return_indices=False)
    values.update(changes)
    source = Spatial(9, 11, 4, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    return OperatorContext("pool", "pool_1", (Operand("x"),), (),
                           (SpatialOperand("x", source),), SimpleNamespace(**values))


@pytest.mark.parametrize("mode", ["max", "average"])
def test_default_stride_uneven_grid_and_backward(mode):
    provider = PoolingGeometry(mode)
    call = context()
    result = provider.forward(call)
    assert (result.output.height, result.output.width) == (4, 3)
    assert result.output.channels == 4
    assert result.output.stride == (2, 3)
    assert result.output.origin == (1, 2)
    assert provider.output_size(((9, 11),), result.size_metadata) == (4, 3)
    lost = provider.backward(call, result, Lost(1, 0, 0, 1)).dependencies[0]
    assert lost.binding_id == "x"
    assert lost.lost == Lost(2, 0, 1, 5)


def test_max_dilation_and_explicit_stride():
    provider = PoolingGeometry("max")
    call = context(kernel_size=3, stride=2, padding=1, dilation=2)
    result = provider.forward(call)
    assert (result.output.height, result.output.width) == (4, 5)
    assert result.output.lost == Lost(1, 1, 1, 1)
    assert provider.output_size(((9, 11),), result.size_metadata) == (4, 5)
    assert provider.backward(call, result, Lost(1, 1, 1, 1)).dependencies[0].lost == Lost(1, 1, 1, 1)


@pytest.mark.parametrize("mode,changes", [("max", {"return_indices": True}),
                                         ("max", {"ceil_mode": True}),
                                         ("average", {"ceil_mode": True})])
def test_unsupported_settings_name_call(mode, changes):
    with pytest.raises(UnsupportedGeometryError, match="pool_1"):
        PoolingGeometry(mode).forward(context(**changes))


def test_rejects_non_nchw_grid():
    call = context()
    binding = call.operands[0]
    call = replace(call, operands=(replace(binding, grid=replace(binding.grid, layout="NHWC")),))
    with pytest.raises(UnsupportedGeometryError, match="NCHW"):
        PoolingGeometry("average").forward(call)


@pytest.mark.parametrize("name", ["kernel_size", "stride", "padding", "dilation"])
def test_rejects_malformed_window_parameters(name):
    invalid = [(2,), (2, 3, 4), -1, 1.5, True, (2, False)]
    if name != "padding":
        invalid.append(0)
    for value in invalid:
        with pytest.raises(UnsupportedGeometryError, match="pool_1.*invalid pooling"):
            PoolingGeometry("max").forward(context(**{name: value}))


def test_padding_cannot_exceed_half_kernel():
    with pytest.raises(UnsupportedGeometryError, match="pool_1.*padding exceeds"):
        PoolingGeometry("average").forward(context(kernel_size=3, padding=2))


def test_empty_interior_reports_grid_and_loss():
    call = context(kernel_size=3, stride=1, padding=1)
    binding = call.operands[0]
    source = replace(binding.grid, height=2, width=2)
    call = replace(call, operands=(replace(binding, grid=source),))
    with pytest.raises(UnsupportedGeometryError, match="pool_1.*2x2.*loss"):
        PoolingGeometry("max").forward(call)


def test_positional_and_named_input_have_identical_geometry_and_dependencies():
    provider = PoolingGeometry("max")
    positional = context()
    named = replace(positional, args=(), kwargs=(("input", Operand("x")),))
    forward = provider.forward(positional)
    assert provider.forward(named) == forward
    lost = Lost(1, 0, 0, 1)
    assert provider.backward(named, forward, lost) == provider.backward(positional, forward, lost)


def test_invalid_input_bindings_are_actionable():
    provider = PoolingGeometry("max")
    call = context()
    malformed = (
        replace(call, args=(), kwargs=()),
        replace(call, args=(Operand("x"), 1)),
        replace(call, kwargs=(("other", 1),)),
        replace(call, kwargs=(("input", Operand("x")),)),
        replace(call, args=(), kwargs=(("input", Operand("x")), ("input", Operand("x")))),
        replace(call, args=(1,)),
    )
    for invalid in malformed:
        with pytest.raises(UnsupportedGeometryError, match="pool_1.*spatial input"):
            provider.forward(invalid)
