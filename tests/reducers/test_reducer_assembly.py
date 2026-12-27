"""Reject malformed positional payloads after head-specific border trimming."""

from types import SimpleNamespace

import pytest
import torch

from lightstream.core.engine.assembly import ModelOutputsMixin
from lightstream.core.engine.tiled_backward import TiledBackwardMixin
from lightstream.core.geometry import Lost, Sides


pytestmark = pytest.mark.cpu_safe


class TileAssembly(ModelOutputsMixin, TiledBackwardMixin):
    """Supply only static crop and stride data for the real alignment code."""

    def __init__(self):
        # Of three rows, slot zero owns [0, 1) and slot one owns [2, 3).
        self.geometry = SimpleNamespace(
            tile_output_lost_all=(Lost(0, 0, 2, 0), Lost(2, 0, 0, 0), Lost(0, 0, 0, 0)),
            output_stride_per_output=((1, 1, 1),) * 3,
        )


@pytest.mark.parametrize("order,error", [
    ((0, 1), "intersection"),
    ((0, 2, 1), "input index order mismatch"),
])
def test_invalid_positional_payloads(order, error):
    """Trigger the intended diagnostic with valid ranks and in-range slots."""
    outputs = tuple(torch.empty(1, 3, 3, 3) for _ in range(3))
    with pytest.raises(RuntimeError, match=error):
        TileAssembly()._align_reducer_input_tiles(
            head_idx=0, tile_outputs=outputs, ordered_indices=order,
            tile_input_y=0, tile_input_x=0, sides=Sides(False, False, False, False),
        )
