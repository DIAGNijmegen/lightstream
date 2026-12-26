"""Small CUDA-only FP64 fixtures covering spatial transitions and mask replay."""

import pytest
import torch
from torch import nn

from lightstream.core.reducers import MeanReducer
from tests.equivalence.test_reference import ResidualCNN
from tests.helpers.equivalence import check_fp64_tiles


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]

# For stride-one 3x3 convolution the valid step is T-2. At T=12,
# T + step is 22. Bracket this transition along both axes.
CASES = [
    pytest.param(12, 12, (12,), id="single"),
    pytest.param(13, 15, (12,), id="near"),
    pytest.param(17, 19, (12, 16), id="odd"),
    pytest.param(21, 21, (12,), id="before"),
    pytest.param(22, 22, (12,), id="at"),
    pytest.param(23, 23, (12,), id="after"),
    pytest.param(24, 24, (12,), id="twice"),
    pytest.param(33, 35, (12, 16), id="shifted"),
]


class MaskedMean(nn.Module):
    """Expose the same mask to the native reducer and streaming engine."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, padding=1)
        self.pool = MeanReducer(accumulator_dtype=torch.float64)

    def forward(self, image, mask=None):
        return self.pool(self.conv(image), mask=mask)


@pytest.mark.parametrize("height,width,sizes", CASES)
@pytest.mark.parametrize("family", ["conv", "residual", "mean"])
def test_fp64_matrix(family, height, width, sizes, record_property):
    """Check all outputs and input and parameter gradients on identical inputs."""
    torch.manual_seed(127)
    factories = {
        "conv": lambda: nn.Conv2d(3, 3, 3, padding=1),
        "residual": ResidualCNN,
        "mean": MaskedMean,
    }
    model = factories[family]().double().cuda().eval()
    image = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float64)
    mask = None
    if family == "mean":
        y = torch.arange(height, device="cuda")[:, None]
        x = torch.arange(width, device="cuda")[None, :]
        mask = (y + 2 * x) % 5 != 0
        upstream = torch.randn_like(image[:, :, :1, :1])
    else:
        upstream = torch.randn_like(image)
    peaks = check_fp64_tiles(model, image, upstream, sizes, mask=mask)
    for name, peak in peaks.items():
        record_property(f"max_abs_{name}", peak)
