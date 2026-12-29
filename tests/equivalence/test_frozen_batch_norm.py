"""CUDA FP64 comparisons against the same frozen untiled BatchNorm."""

import pytest
import torch
from torch import nn

from tests.helpers.equivalence import check_fp64_tiles


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("height,width,sizes", [
    (13, 15, (12,)), (17, 19, (12, 16)), (24, 24, (12,)),
    (33, 35, (12, 16)),
])
def test_frozen_batch_norm_fp64(height, width, sizes):
    torch.manual_seed(127)
    model = nn.Sequential(nn.Conv2d(3, 3, 3, padding=1), nn.BatchNorm2d(3),
                          nn.ReLU(), nn.Conv2d(3, 3, 1)).double().cuda().eval()
    model[1].requires_grad_(False)
    image = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float64)
    upstream = torch.randn_like(image)
    check_fp64_tiles(model, image, upstream, sizes)
