# ConvNeXt and InceptionNeXt

Use a depthwise spatial convolution and pointwise channel mixing for a small ConvNeXt-style block. This CUDA example uses only the core package. Each pixel has four channels after the stem. The seven-pixel stencil requires three pixels of context on each interior side.

```python
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.layers import ChannelLayerNorm, LayerScale


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(4, 4, 7, padding=3, groups=4),
            ChannelLayerNorm(4),
            nn.Conv2d(4, 8, 1),
            nn.GELU(),
            nn.Conv2d(8, 4, 1),
            LayerScale((1, 4, 1, 1), 0.125),
        )

    def forward(self, image):
        return image + self.body(image)


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    model = nn.Sequential(nn.Conv2d(3, 4, 1), Residual()).double().eval()
engine = prepare_streaming(model, tile_size=16, normalize_on_gpu=False)
image = torch.randn(1, 3, 35, 39, device="cuda", dtype=torch.float64)
with torch.inference_mode():
    features = engine(image)
    assert features.shape == (1, 4, 35, 39)
    print(tuple(features.shape))
```

A residual sum needs matching spatial grids on both branches. Channel normalization computes statistics over the channel vector of a single position. A normalization that includes height or width mixes locations and changes when the crop shifts. Use the [custom model guide](../tutorials/custom_models.md) to check a deeper block.

## Upstream builders

Install [timm](../getting_started/installation.md) for the factory families. The ConvNeXt helper retains the stem and first four stages. InceptionNeXt retains the stem and up to four stages. Each returns a spatial tensor for a separate [task head](../tutorials/interfaces.md). Use `pretrained=True` to request available upstream weights and `model_kwargs` for the upstream builder. Defaults avoid a download.

The ConvNeXt factories set backbone Dropout modules to evaluation mode before tracing so their masks are deterministic for replay; other module modes remain as built. A later `train()` call can reactivate Dropout, so return those modules to evaluation mode before replay. Direct `prepare_streaming` callers must set their own Dropout modes. The factories temporarily set existing gamma values to one before cold geometry generation. User before-callbacks run after that change. Lightstream restores the entry state before after-callbacks. A compatible [cache hit](../modules/preparation.md) skips these callbacks.

Check the actual graph for the installed timm version and selected variant. Custom normalization subclasses, stochastic depth, channel splits and concatenation may require extra rules. InceptionNeXt also depends on fixed BatchNorm statistics. When a rule rejects a graph, use an evaluation-mode backbone and follow the [extension recipe](../developer_guide/extensions.md) for unsupported local calls. The small block above exercises the common local operations independently of vendor graph changes.

## Factory reference

For a prepared feature extractor the classifier is omitted, so attach a head for the intended task. Deterministic replay and operator coverage depend on the resolved graph. The named families remain available during migration from measured preparation.

See the [ConvNeXt](../api/models.md#convnext) and [InceptionNeXt](../api/models.md#inceptionnext) signatures.
