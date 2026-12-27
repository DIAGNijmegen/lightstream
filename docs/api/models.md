# Model factories

Choose the backbone's native output before choosing its classification head. ResNet, ConvNeXt, InceptionNeXt and the NCHW neighborhood attention models return spatial features. For a task recipe, inspect the public output structure before constructing a loss. A terminal reducer returns one tensor even when its backbone exports several internal operands.

Import the names below from `lightstream.models` or from the corresponding family. The reference uses the family's `factories.py` so static tools can follow the lazy exports. The [public preparation API](../modules/preparation.md) lists the cache, device and callback settings accepted through the options mapping.

## Choose an output and weights

TestNet's segmentation encoder halves each dimension three times. Its nearest-neighbor decoder doubles each dimension three times. For this single 256 × 256 tile the final convolution produces one score per image pixel. The model initializes locally and accepts floating-point inputs in model units.

```python
import torch

from lightstream.models import streaming_testnet_segment


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    engine = streaming_testnet_segment(
        tile_size=256, normalize_on_gpu=False, copy_to_gpu=False, verbose=False,
    )
engine.eval()
image = torch.randn(1, 3, 256, 256, dtype=torch.float32, device="cuda")
with torch.inference_mode():
    scores = engine(image)
assert scores.shape == (1, 1, 256, 256)
```

For torchvision supply the matching weights enum if you intend to fetch pretrained parameters. Other feature families use `pretrained` and forward `model_kwargs` to the underlying model builder. In distributed training, choose the rank's CUDA device before its factory runs. See [the adapter](../modules/classification.md) for a deferred factory.

A segmentation recipe can return several native resolutions. Look up the [output path and stride](../modules/scnn.md#selecting-the-stride-for-an-output) for each dense leaf. The [reducer guide](../modules/reducers.md) covers the domain of a spatial mask and the difference between public and internal outputs.

## SEGMENT

::: lightstream.models.segment.factories.streaming_wss
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## SSHR

::: lightstream.models.sshr.factories.streaming_sshr
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## TESTNET

::: lightstream.models.testnet.factories.streaming_testnet
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.testnet.factories.streaming_testnet_segment
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## RESNET

::: lightstream.models.resnet.factories.split_resnet
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.resnet.factories.streaming_resnet18
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.resnet.factories.streaming_resnet34
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.resnet.factories.streaming_resnet50
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## CONVNEXT

::: lightstream.models.convnext.factories.streaming_convnext_atto
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_atto_ols
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_femto
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_femto_ols
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_pico
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_pico_ols
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_nano
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_nano_ols
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_tiny_hnf
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_tiny
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.convnext.factories.streaming_convnext_small
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## INCEPTIONNEXT

::: lightstream.models.inceptionnext.factories.streaming_inceptionnext_atto
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.inceptionnext.factories.streaming_inceptionnext_tiny
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.inceptionnext.factories.streaming_inceptionnext_small
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.inceptionnext.factories.streaming_inceptionnext_base
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.inceptionnext.factories.streaming_inceptionnext_base_384
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## NAT

::: lightstream.models.nat.factories.streaming_nat_nano
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.nat.factories.streaming_nat_pico
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.nat.factories.streaming_nat_mini
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.nat.factories.streaming_nat_tiny
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.nat.factories.streaming_nat_small
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.models.nat.factories.streaming_nat_base
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []
