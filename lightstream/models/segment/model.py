"""
https://github.com/Nexuslkl/Swin_MIL/blob/main/models/swin_mil.py

"""
import torch
from torch import Tensor
import torch.nn as nn

from lightstream.models.segment.resnet import make_resnet_backbone
from lightstream.core.reducers import LogitAttentionPoolingReducer

class WSSSpatial(nn.Module):
    """Return three input-resolution segmentation maps and their fused map."""

    def __init__(
        self,
        encoder: str,
        weights: str | None = "default",
    ):
        super().__init__()
        self.backbone, self.channels = make_resnet_backbone(
            encoder, weights=weights, include_layer4=False
        )

        self.sigmoid = nn.Sigmoid()
        self.decoder1 = nn.Sequential(
            nn.Conv2d(64, 1, 1),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        )
        self.decoder2 = nn.Sequential(
            nn.Conv2d(128, 1, 1),
            nn.Upsample(scale_factor=8, mode="bilinear", align_corners=False),
        )
        self.decoder3 = nn.Sequential(
            nn.Conv2d(256, 1, 1),
            nn.Upsample(scale_factor=16, mode="bilinear", align_corners=False),
        )


        self.w = [0.3, 0.4, 0.3]

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x1, x2, x3 = self.backbone(x)

        m1 = self.decoder1(x1)
        m2 = self.decoder2(x2)
        m3 = self.decoder3(x3)

        m = 0.3 * m1 + 0.4 * m2 + 0.3 * m3
        return m1, m2, m3, m


class WSS(WSSSpatial):
    """Apply terminal attention pooling to the four spatial segmentation maps."""

    def __init__(self, encoder: str, weights: str | None = "default",
                 reducer_accumulator_dtype: torch.dtype | None = None):
        super().__init__(encoder, weights)
        options = dict(accumulator_dtype=reducer_accumulator_dtype, mask_resize=True, stopgrad_attention=True)
        self.red1 = LogitAttentionPoolingReducer(**options)
        self.red2 = LogitAttentionPoolingReducer(**options)
        self.red3 = LogitAttentionPoolingReducer(**options)
        self.red4 = LogitAttentionPoolingReducer(**options)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        m1, m2, m3, m = super().forward(x)
        return (
            self.red1(m1, mask=mask),
            self.red2(m2, mask=mask),
            self.red3(m3, mask=mask),
            self.red4(m, mask=mask),
        )


if __name__ == "__main__":
    from torchinfo import summary

    print(" is cuda available? ", torch.cuda.is_available())
    img = torch.rand((1, 3, 480, 480)).to("cuda")
    network = WSS("resnet18")
    network.to("cuda")

    out_streaming = network(img)
    print(out_streaming)

    summary(network, (1, 3, 480, 480), depth=6)
