"""Whole-image CNN, residual, ConvNeXt and segmentation optimizer controls."""

import pytest
import torch
from torch import nn

from lightstream.core.layers import ChannelLayerNorm, LayerScale
from tests.equivalence.engine_reference import compare_tiles


pytestmark = pytest.mark.cuda


class ResidualBlock(nn.Module):
    """Sum a spatial path and a skip while both depend on the input stem."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1), nn.GELU(), nn.Conv2d(4, 4, 1))

    def forward(self, x):
        return x + self.body(x)


class ConvNeXtBlock(nn.Module):
    """Use a seven-pixel depthwise stencil and a channel-local expansion."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(4, 4, 7, padding=3, groups=4), ChannelLayerNorm(4),
            nn.Conv2d(4, 8, 1), nn.GELU(), nn.Conv2d(8, 4, 1),
            LayerScale((1, 4, 1, 1), 0.125),
        )

    def forward(self, x):
        return x + self.body(x)


class Segmentation(nn.Module):
    """Decode a coarse image alongside a full-resolution shortcut."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 1)
        self.encoder = nn.Conv2d(4, 4, 2, stride=2)
        self.decoder = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.logits = nn.Conv2d(4, 2, 1)

    def forward(self, x):
        shallow = self.stem(x)
        coarse = self.encoder(shallow)
        return {"aux": coarse, "logits": self.logits(shallow + self.decoder(coarse))}


def _network(family):
    if family == "segmentation":
        return Segmentation()
    block = {
        "cnn": lambda: nn.Sequential(nn.Conv2d(4, 4, 3, padding=1), nn.GELU()),
        "residual": ResidualBlock,
        "convnext": ConvNeXtBlock,
    }[family]()
    return nn.Sequential(nn.Conv2d(3, 4, 1), block, nn.Conv2d(4, 2, 1))


@pytest.mark.parametrize("family", ["cnn", "residual", "convnext", "segmentation"])
@pytest.mark.parametrize("height,width,sizes", [
    pytest.param(8, 10, (12, 16), id="smaller"),
    pytest.param(12, 12, (12,), id="exact"),
    pytest.param(14, 18, (12, 16), id="near"),
    pytest.param(24, 24, (12,), id="double"),
    pytest.param(34, 38, (12, 16), id="shifted"),
])
def test_native_heads_gradients_and_optimizer_step(family, height, width, sizes):
    """Use the same parameter snapshot and native gradients across both tile sizes."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for native and streamed model parity")
    torch.manual_seed(738)
    if family != "segmentation" and (height, width) == (34, 38):
        # Shift both last origins by odd amounts on the stride-one lattice.
        height, width = 35, 39
    model = _network(family).double().cuda().eval()
    image = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float64)
    compare_tiles(model, image, sizes)
