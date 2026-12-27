# ResNet feature maps

The spatial part of ResNet-18 produces 512 channels at a nominal stride of 32 input pixels. Use fixed BatchNorm statistics during analytical preparation and every replay. This example starts with an evaluation-mode torchvision network and checks the final strided grid on CUDA. It uses no downloaded weights.

```python
import torch

if not torch.cuda.is_available():
    raise SystemExit("ResNet inference requires CUDA")

from torchvision.models import resnet18

from lightstream import prepare_streaming
from lightstream.models.resnet.factories import split_resnet


with torch.device("cuda"):
    backbone = split_resnet(resnet18(weights=None)).eval()
engine = prepare_streaming(backbone, tile_size=512, normalize_on_gpu=False)
image = torch.randn(1, 3, 544, 576, device="cuda")
with torch.inference_mode():
    features = engine(image, validate_input_alignment=True)
    assert features.shape == (1, 512, 17, 18)
    print(tuple(features.shape))
```

The feature extractor contains the stem through `layer4`. Pool the stitched result and attach a linear head for [classification](../tutorials/interfaces.md). With standard widths, ResNet-34 also returns 512 channels and ResNet-50 returns 2048. For ResNet-50 a dilated configuration can change the stride. Inspect `engine.named_output_strides` and choose a new valid tile for that configuration.

## Weights and modes

The named factories below accept the matching torchvision `weights` enum. Requesting `ResNet18_Weights.DEFAULT` can download a checkpoint. Pass architecture options through `model_kwargs`. Keep checkpoint preprocessing consistent with [the data guide](../tutorials/dataloading.md).

The named builders construct BatchNorm in training mode by default. Keeping a module during installation still requires its analytical rule to accept the mode. If setup reports unfrozen BatchNorm, use the explicit split and `.eval()` above before preparation. Switching modes after a failed factory call is too late. Evaluation mode keeps fixed statistics and still allows weight gradients. Reapply it to BatchNorm after any recursive `train()` call.

For one dense decoder or several pooled scores, see [segmentation models](../tutorials/segmentation.md). See [feature extractor options](convnext.md) for other model families.

## Factory reference

Put the reference network in evaluation mode before preparing it. The compatibility factory can still request leaves that have analytical rules. A keep list cannot authorize training-mode batch statistics or establish geometry for an unknown layer.

::: lightstream.models.resnet.factories.split_resnet

::: lightstream.models.resnet.factories.streaming_resnet18

::: lightstream.models.resnet.factories.streaming_resnet34

::: lightstream.models.resnet.factories.streaming_resnet50
