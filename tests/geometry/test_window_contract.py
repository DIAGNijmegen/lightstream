"""Hand-derived, model-free window geometry examples."""

import pytest

from lightstream.core.analytical_geometry.operators.spatial.window import (
    window_dependency_loss, window_geometry,
)
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def test_asymmetric_dilated_even_window_and_dependency_envelope():
    source = Spatial(17, 23, 3, (2, 3), (1, 2), Lost(1, 2, 3, 4))
    # Effective spans are 4 x 4. Valid output indices are [1, 6) x [2, 6).
    output = window_geometry(source, (4, 2), (2, 3), (1, 2), (1, 3), 7)
    assert output == Spatial(8, 8, 7, (4, 9), (3, -1), Lost(1, 2, 2, 2), phase=(0, -6))
    # First/last retained taps bound [1, 13) x [4, 17) on the input.
    assert window_dependency_loss(source, output, output.lost, (4, 2), (2, 3),
                                  (1, 2), (1, 3)) == Lost(1, 4, 4, 6)


def test_three_padded_convolutions_and_backwards_envelopes():
    source = Spatial(32, 32, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    grids = [source]
    for _ in range(3):
        grids.append(window_geometry(grids[-1], 3, 1, 1, 1, 3))
    assert [32 - grid.lost.left - grid.lost.right for grid in grids] == [32, 30, 28, 26]
    assert [grid.lost for grid in grids] == [Lost(n, n, n, n) for n in range(4)]
    lost = grids[-1].lost
    for index in (2, 1, 0):
        lost = window_dependency_loss(grids[index], grids[index + 1], lost, 3, 1, 1, 1)
        assert lost == Lost(index, index, index, index)


def test_envelope_clips_model_padding_and_preserves_resampling():
    source = Spatial(8, 10, 2, (2, 4), (0, 0), Lost(0, 0, 0, 0), resampled=True)
    output = window_geometry(source, 3, 1, 1, 1, 5)
    assert output.resampled
    assert window_dependency_loss(source, output, Lost(0, 0, 0, 0), 3, 1, 1, 1) == Lost(0, 0, 0, 0)


def test_lattice_phase_separates_even_centers_from_whole_cell_shifts():
    source = Spatial(10, 10, 1, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    decimated = window_geometry(source, 1, 2, 0, 1, 1)
    pooled = window_geometry(source, 2, 2, 0, 1, 1)
    shifted = window_geometry(source, 3, 1, 0, 1, 1)
    assert decimated.origin == (0, 0)
    assert pooled.origin == (1, 1)
    assert decimated.phase == pooled.phase == (0, 0)
    assert shifted.phase == (2, 2)
    wide = window_geometry(source, 4, 2, 0, 1, 1)
    assert wide.phase == (2, 2)
    padded = window_geometry(source, 2, 1, 1, 1, 1)
    assert padded.phase == (-1, -1)


def test_block_phase_is_axis_specific_and_preserves_input_displacement():
    source = Spatial(96, 98, 1, (32, 32), (8, 0), Lost(0, 0, 0, 0), phase=(8, 0))
    # Both axes yield 12 cells. The width window overlaps the next block
    # and its first center is one source cell beyond the block center.
    output = window_geometry(source, (8, 10), 8, 0, 1, 1)
    assert (output.height, output.width) == (12, 12)
    assert output.origin == (232, 288)
    assert output.phase == (8, 256)


def test_even_windows_preserve_cancelling_half_cell_shifts():
    source = Spatial(10, 10, 1, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    first = window_geometry(source, 2, 1, 0, 1, 1)
    second = window_geometry(first, 2, 1, 1, 1, 1)
    assert (first.height, first.width, first.origin) == (9, 9, (1, 1))
    assert first.phase == (1, 1)
    assert (second.height, second.width, second.origin) == (10, 10, (0, 0))
    assert second.phase == source.phase
