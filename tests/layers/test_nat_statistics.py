"""Check neighborhood support with symbolic grids and no attention backend."""

from types import SimpleNamespace

import pytest
import torch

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


@pytest.mark.parametrize("invalid_output", [0.0, float("nan")])
def test_nat_border_uses_the_input_grid_and_declared_support(invalid_output):
    """Output sentinel values have no effect on the certified input region."""
    source = Spatial(12, 13, 2, (1, 1), (0, 0), Lost(1, 2, 2, 1))
    provider = NeighborhoodAttentionGeometry()
    # The original 5x3 fixture used dilation (1, 2). The spatial rule rejects
    # nonunit dilation instead of silently assigning an unsafe support window.
    def bind(kernel, dilation):
        module = SimpleNamespace(kernel_size=kernel, dilation=dilation)
        return OperatorContext("attention", "attention_1", (Operand("x"),), (),
                               (SpatialOperand("x", source),), module)

    with pytest.raises(UnsupportedGeometryError, match="dilation 1"):
        provider.forward(bind((5, 3), (1, 2)))
    call = bind((5, 5), (1, 1))
    valid = provider.forward(call)
    expected = Lost(top=3, left=4, bottom=4, right=3)
    assert valid.output.lost == expected
    assert provider.backward(call, valid, expected).dependencies[0].lost == source.lost
    assert (valid.output.height, valid.output.width) == (12, 13)
    support = torch.zeros((12, 13), dtype=torch.bool)
    support[expected.top:-expected.bottom, expected.left:-expected.right] = True
    values = torch.full((12, 13), invalid_output)
    values[3:8, 4:10] = 1
    assert torch.equal(values.eq(1), support)
