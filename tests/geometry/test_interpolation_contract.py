"""Data-only interpolation geometry checks; no model execution."""

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def context(mode="bilinear", scale=(2, 4), corners=False, lost=None):
    grid = Spatial(8, 10, 3, (4, 8), (2, 6), lost or Lost(1, 2, 3, 1))
    return OperatorContext("resize", "resize_1", (Operand("x"),), (),
                           (SpatialOperand("x", grid),), (mode, scale, corners))


def test_forward_scale_strides_alignment_and_size_are_call_local():
    provider = InterpolationGeometry()
    result = provider.forward(context())
    assert (result.output.height, result.output.width) == (16, 40)
    assert result.output.lost == Lost(3, 10, 7, 6)
    assert result.output.origin == (2, 6)
    assert result.output.stride == (2, 2)
    assert result.output.resampled
    assert result.alignment == (4, 8)
    assert result.size_metadata == ("bilinear", (2, 4), (4, 8), (2, 2))
    assert provider.output_size(((11, 13),), result.size_metadata) == (22, 52)
    nearest = provider.forward(context("nearest", (2, 4), None))
    assert nearest.output.lost == Lost(2, 8, 6, 4)
    assert provider.output_size(((11, 13),), result.size_metadata) == (22, 52)


def test_shifted_output_dependency_envelopes_keep_shared_bilinear_inputs():
    provider = InterpolationGeometry()
    bilinear = context("bilinear", (2, 2), False, Lost(0, 0, 0, 0))
    nearest = context("nearest", (2, 2), None, Lost(0, 0, 0, 0))
    # The retained output rows 5..10 read bilinear inputs 2..5, while
    # nearest reads 2..5. Rows 6..10 read bilinear 2..5 but nearest 3..5.
    shifted = Lost(6, 6, 5, 9)
    assert provider.backward(bilinear, provider.forward(bilinear), shifted).dependencies[0].lost == Lost(2, 2, 2, 4)
    assert provider.backward(nearest, provider.forward(nearest), shifted).dependencies[0].lost == Lost(3, 3, 2, 4)
    # Both neighboring owned output ranges can reach input 2. Replay adds
    # their contributions instead of assigning that input to one tile.
    first = Lost(0, 0, 10, 14)
    second = Lost(6, 6, 0, 0)
    assert provider.backward(bilinear, provider.forward(bilinear), first).dependencies[0].lost == Lost(0, 0, 4, 6)
    assert provider.backward(bilinear, provider.forward(bilinear), second).dependencies[0].lost == Lost(2, 2, 0, 0)


def test_boundary_sides_and_safe_spacing_use_output_grid():
    provider = InterpolationGeometry()
    result = provider.forward(context("bilinear", (2, 2), False, Lost(0, 0, 0, 0)))
    assert result.output.lost == Lost(1, 1, 1, 1)
    assert provider.backward(context("bilinear", (2, 2), False, Lost(0, 0, 0, 0)), result,
                             Lost(0, 0, 0, 0)).dependencies[0].lost == Lost(0, 0, 0, 0)
    # Valid width in input pixels; round down to the required input lattice.
    safe_width = (result.output.width - 1 - 1) * result.output.stride[1]
    assert safe_width == 72
    assert safe_width // result.alignment[1] * result.alignment[1] == 72


@pytest.mark.parametrize("mode,scale,corners", [
    ("bilinear", 2, True), ("nearest", 2, False), ("bicubic", 2, False),
    ("bilinear", 1.5, False), ("bilinear", (3, 2), False),
    ("bilinear", None, False), ("bilinear", float("inf"), False),
])
def test_rejects_unsupported_configuration_with_call_diagnostic(mode, scale, corners):
    with pytest.raises(UnsupportedGeometryError) as error:
        InterpolationGeometry().forward(context(mode, scale, corners))
    assert "resize" in str(error.value)
    assert "resize_1" in str(error.value)
    assert "Remedy" in str(error.value)


def test_keyword_input_matches_positional_forward_and_backward():
    provider = InterpolationGeometry()
    positional = context()
    keyword = OperatorContext(positional.target, positional.call_id, (),
                              (("input", Operand("x")),), positional.operands,
                              positional.configuration)
    expected = provider.forward(positional)
    actual = provider.forward(keyword)
    assert actual == expected
    assert provider.backward(keyword, actual, Lost(6, 8, 2, 4)) == provider.backward(
        positional, expected, Lost(6, 8, 2, 4)
    )


@pytest.mark.parametrize("args,kwargs", [
    ((Operand("x"),), (("input", Operand("x")),)),
    ((), (("input", Operand("x")), ("input", Operand("x")))),
])
def test_duplicate_input_binding_reports_call_and_remedy(args, kwargs):
    original = context()
    duplicate = OperatorContext(original.target, original.call_id, args, kwargs,
                                original.operands, original.configuration)
    with pytest.raises(UnsupportedGeometryError) as error:
        InterpolationGeometry().forward(duplicate)
    assert "resize_1" in str(error.value)
    assert "input is bound more than once" in str(error.value)
    assert "supply the spatial input once" in str(error.value)
