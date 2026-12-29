"""Grouped reducer crops cover shifted image edges exactly once."""

from types import SimpleNamespace

import pytest
import torch

from lightstream.core.analytical_geometry.alignment import replay_alignment
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.engine.planning import ImageTilePlan
from lightstream.core.geometry import Lost, claim_output_region, tile_grid


@pytest.mark.cuda
def test_grouped_crop_claims_shifted_tiles_once_in_both_passes():
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for grouped reducer ownership")
    height, width = 23, 25
    first = Spatial(10, 10, 1, (1, 1), (0, 0), Lost(3, 3, 0, 0))
    second = Spatial(10, 10, 1, (1, 1), (0, 0), Lost(0, 0, 3, 3))
    geometry = SimpleNamespace(output_grids=(first, second), output_paths=("a", "b"),
                               reducer_groups=((0, 1),), required_input_alignment=(1, 1))
    common = Lost(3, 3, 3, 3)
    alignment, step = replay_alignment(geometry, (common, common))
    assert step == (4, 4)
    rows, columns = tile_grid(height, width, 10, 10, *step)
    plan = ImageTilePlan(height, width, 10, 10, *step, rows, columns, alignment)
    tiles = list(plan)
    assert (tiles[-1][0], tiles[-1][1]) == (13, 15)
    for _phase in ("forward", "backward"):
        claimed = []
        counts = torch.zeros((height, width), device="cuda", dtype=torch.int32)
        for y, x, sides in tiles:
            y0, x0 = y + (0 if sides.top else 3), x + (0 if sides.left else 3)
            y1 = min(height, y + 10 - (0 if sides.bottom else 3))
            x1 = min(width, x + 10 - (0 if sides.right else 3))
            owned = claim_output_region((y0, y1, x0, x1), None, claimed,
                                        (height, width), torch.device("cuda"))
            counts[y0:y1, x0:x1] += owned
        assert torch.all(counts == 1)


@pytest.mark.cuda
@pytest.mark.parametrize("height,width", [(11, 13), (19, 25), (28, 34), (36, 42)])
def test_grouped_reducer_matches_fp64_reference_across_tile_shapes(height, width):
    from torch import nn

    from lightstream.core.reducers import SoftmaxAttentionReducer
    from tests.equivalence.engine_reference import compare_tiles

    class GroupedReducer(nn.Module):
        def __init__(self):
            super().__init__()
            self.values = nn.Conv2d(3, 2, (7, 1), padding=(3, 0))
            self.logits = nn.Conv2d(3, 1, (1, 7), padding=(0, 3))
            self.reducer = SoftmaxAttentionReducer(accumulator_dtype=torch.float64)

        def forward(self, image):
            return self.reducer(self.values(image), self.logits(image))

        def reference(self, image):
            values, logits = self.values(image), self.logits(image)
            weights = logits.flatten(2).softmax(dim=-1).reshape_as(logits)
            return (values * weights).sum(dim=(-2, -1), keepdim=True)

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for grouped reducer parity")
    torch.manual_seed(487)
    model = GroupedReducer().to(device="cuda", dtype=torch.float64).eval()
    image = torch.randn((1, 3, height, width), device="cuda", dtype=torch.float64)
    compare_tiles(model, image, (12, 16), native_forward=model.reference, strict_sizes=(12,))
