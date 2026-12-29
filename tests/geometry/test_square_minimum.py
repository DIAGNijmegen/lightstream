"""Independent rectangular window expectations through public analysis."""

import pytest
from torch import nn

from lightstream import analyze_geometry
from lightstream.core.analytical_geometry.errors import InvalidTileError


pytestmark = pytest.mark.cpu_safe


def test_rectangular_window_square_minimum_and_report():
    # A 3 x 11 window with stride 2 x 3 needs 3 x 11 input positions;
    # the first legal square has side 11. Strides align origins, not tile extents.
    model = nn.Sequential(nn.Conv2d(7, 1, (3, 11), stride=(2, 3), device="meta"))
    analysis = analyze_geometry(model, channels=7)
    assert analysis.minimum_tile_size == (3, 11)
    assert analysis.minimum_square_tile_size == 11
    assert analysis.tile_multiple == (1, 1)
    assert analysis.required_input_alignment == (2, 3)
    analysis.for_tile((3, 11))
    with pytest.raises(InvalidTileError, match="width"):
        analysis.for_tile(10)
    reports = []
    plan = analysis.for_tile(11, report=reports.append)
    assert plan["plan"][9] == (10, 3)
    assert "11" in reports[0] and "width" in reports[0]
