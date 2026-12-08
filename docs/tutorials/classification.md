# Image classification

`StreamingClassifier` combines a streamed backbone with a head and loss. It
owns manual optimization, gradient accumulation, and distributed gradient
synchronization. Supply the prepared-engine factory through `engine_factory=`.

```python
from functools import partial

from lightning.pytorch import Trainer
from torch import nn

from torchvision.models import ResNet18_Weights
from lightstream.models import streaming_resnet18
from lightstream.pl import StreamingClassifier

# The factory is called in Lightning setup(), after distributed initialization.
engine_factory = partial(
    streaming_resnet18,
    tile_size=2560,
    weights=ResNet18_Weights.DEFAULT,
)
model = StreamingClassifier(
    engine_factory=engine_factory,
    head=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 2)),
    loss_fn=nn.CrossEntropyLoss(),
    accumulate_grad_batches=1,
)
trainer = Trainer(accelerator="gpu", devices=1, max_epochs=15, precision="16-mixed")
# Supply train_loader and valid_loader from your dataset.
trainer.fit(model, train_loader, valid_loader)
```

Each loader should yield `(image, target)` with RGB images in NCHW layout and
batch size one. Default streaming normalization expects pixel values in
`[0, 255]` and applies ImageNet mean and standard deviation. Choose a tile size
large enough for the backbone's receptive field; larger tiles use more GPU
memory. Spatial normalization layers with global training statistics remain
frozen during streamed training.

Set gradient accumulation on `StreamingClassifier`; leave the Trainer's
`accumulate_grad_batches` at one. New factories return feature extractors and
default to no pretrained weights unless `weights` is supplied.

## Training-policy follow-ups

The preparation refactor preserves the template's training implementation.
Separate follow-up work remains for final partial accumulation groups,
multi-node synchronization checks based on global world size, and a numerical
distributed-training test establishing exactly-once gradient synchronization.

The repository's `examples/camelyon.py` shows the same factory pattern with a
whole-slide dataset. The [interface guide](interfaces.md) also shows a tiny
backbone, a plain PyTorch training step, and rank-zero cache preparation.
