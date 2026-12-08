# ResNet

`streaming_resnet18`, `streaming_resnet34`, and `streaming_resnet50` return
prepared feature extractors. They accept torchvision weight enums and default
to no pretrained weights. Use `model_kwargs` for torchvision constructor
arguments and streaming keywords for preparation settings.

```python
from torchvision.models import ResNet50_Weights
from lightstream.models import streaming_resnet50

engine = streaming_resnet50(
    tile_size=512,
    weights=ResNet50_Weights.DEFAULT,
    model_kwargs={"replace_stride_with_dilation": [False, True, True]},
    tile_cache_path="resnet50.geometry",
)
```

Each factory includes the complete spatial backbone through layer4 and preserves
BatchNorm layers. Apply a task-specific head outside the streaming engine.

::: lightstream.models.resnet.factories.streaming_resnet18

::: lightstream.models.resnet.factories.streaming_resnet34

::: lightstream.models.resnet.factories.streaming_resnet50
