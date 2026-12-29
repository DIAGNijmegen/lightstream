"""Metadata-only tests of neighborhood attention geometry."""

from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import (
    Operand, OperatorContext, SpatialOperand,
)
from lightstream.core.analytical_geometry.operators.spatial.attention import (
    NeighborhoodAttentionGeometry,
)
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def context(grid, kernel=(3, 5), dilation=(1, 1)):
    return OperatorContext("attention", "attention_1", (Operand("x"),), (),
                           (SpatialOperand("x", grid),),
                           SimpleNamespace(kernel_size=kernel, dilation=dilation))


def test_interior_queries_preserve_grid_and_directional_support():
    grid = Spatial(12, 16, 8, (2, 3), (1, -1), Lost(1, 2, 2, 1))
    call = context(grid)
    provider = NeighborhoodAttentionGeometry()
    result = provider.forward(call)
    assert (result.output.height, result.output.width) == (12, 16)
    assert result.output.stride == (2, 3)
    assert result.output.origin == (1, -1)
    assert result.output.lost == Lost(2, 4, 3, 3)
    assert provider.backward(call, result, result.output.lost).dependencies[0].lost == grid.lost
    assert provider.output_size(((19, 25),), result.size_metadata) == (19, 25)


def test_true_edge_queries_use_shifted_full_windows():
    grid = Spatial(12, 16, 8, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    call = context(grid)
    provider = NeighborhoodAttentionGeometry()
    result = provider.forward(call)
    # The first and last query each shift their complete window into the image.
    dependency = provider.backward(call, result, Lost(0, 0, 11, 15))
    assert dependency.dependencies[0].lost == Lost(0, 0, 9, 11)
    dependency = provider.backward(call, result, Lost(11, 15, 0, 0))
    assert dependency.dependencies[0].lost == Lost(9, 11, 0, 0)


@pytest.mark.parametrize("grid,kernel,dilation,fragment", [
    (Spatial(12, 16, 8, (1, 1), (0, 0), Lost(0, 0, 0, 0), layout="NHWC"), (3, 5), (1, 1), "NCHW"),
    (Spatial(12, 16, 8, (1, 1), (0, 0), Lost(0, 0, 0, 0)), (3, 5), (1, 2), "dilation 1"),
    (Spatial(12, 16, 8, (1, 1), (0, 0), Lost(0, 0, 0, 0)), (2, 5), (1, 1), "odd kernel"),
    (Spatial(2, 16, 8, (1, 1), (0, 0), Lost(0, 0, 0, 0)), (3, 5), (1, 1), "smaller"),
])
def test_unsupported_geometry_reports_call_and_remedy(grid, kernel, dilation, fragment):
    with pytest.raises(UnsupportedGeometryError) as error:
        NeighborhoodAttentionGeometry().forward(context(grid, kernel, dilation))
    assert all(value in str(error.value) for value in ("attention_1", fragment, "Remedy"))
