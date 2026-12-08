# PyTorch and Lightning interfaces

Use a named factory such as `streaming_resnet18()` for a supported backbone, or
`lightstream.prepare_streaming()` for a custom backbone. Both return a prepared
`StreamingEngine`, which is a PyTorch `nn.Module`. These backbones return
features; apply your classification head separately. The named ResNet, ConvNeXt,
and InceptionNeXt factories include their complete spatial backbones and omit
the upstream classifier.

Lightning is optional. Its adapter accepts an `engine_factory` and calls it
during `setup()`, after distributed initialization.

## A plain PyTorch loop

The forward pass releases tile activations. Backward replays tiles using the
feature gradient from the head.

```python
import torch
from torch import nn
from lightstream import prepare_streaming

backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GELU())
model = prepare_streaming(backbone, tile_size=32)
head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()])

# Default normalization expects RGB pixel values in [0, 255].
image = torch.randint(0, 256, (1, 3, 65, 71), dtype=torch.uint8)
target = torch.tensor([1])
optimizer.zero_grad()
features = model(image).requires_grad_(True)
loss = nn.functional.cross_entropy(head(features), target)
loss.backward()
model.backward(image, features.grad)
optimizer.step()
```

For a supported model, replace preparation with a named factory:

```python
from torchvision.models import ResNet18_Weights
from lightstream.models import streaming_resnet18

model = streaming_resnet18(
    tile_size=512,
    weights=ResNet18_Weights.DEFAULT,
    tile_cache_path="resnet18.geometry",
)
```

New factories default to no pretrained weights. Use `model_kwargs` for upstream
architecture options; streaming settings are passed to preparation. Family
helpers retain settings such as BatchNorm preservation, temporary gamma
callbacks, and NAT attention preservation.

In distributed PyTorch, initialize the process group and select the local device
before calling preparation on **every rank**, before optimizer construction.
A backbone factory can defer construction until the coordinated preparation
flow. Preparation establishes geometry; your training loop must also define
gradient synchronization for the detached features and tiled replay.

## Lightning classification

Pass a picklable factory that returns an engine. The adapter calls it once in
`setup()`; no deferred wrapper is needed.

```python
from functools import partial
from torch import nn
from lightstream.models import streaming_resnet18
from lightstream.pl import StreamingClassifier

model = StreamingClassifier(
    engine_factory=partial(
        streaming_resnet18,
        tile_size=512,
        tile_cache_path="resnet18.geometry",
    ),
    head=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 2)),
    loss_fn=nn.CrossEntropyLoss(),
    accumulate_grad_batches=1,
)
```

The template owns the loss, optimizer, manual gradient accumulation and
gradient synchronization. Set accumulation on the template; leave the Trainer's
`accumulate_grad_batches` at its default of one. For another task, subclass
`LightningStreamingModule` and supply your own training policy.

See `examples/camelyon.py` for the whole-slide classification example.

## Preparation and cache ownership

Every rank constructs a local backbone and installs its own engine. **Only
global rank zero computes geometry**, on CPU by default. It probes output
structure, validates supplied or persisted geometry, and measures on a miss.
A compatible cache skips geometry measurement and both constructor callback
lists; rank zero still runs metadata probes.

Rank zero broadcasts CPU geometry or its setup error. Peers install the payload
without metadata forwards, disk reads, or measurement. Construction and
installation errors are communicated before successful preparation returns.
Peers do not need shared cache storage.

Disk persistence is optional: omit `tile_cache_path` to avoid cache files. Writes
use atomic replacement. Independent jobs sharing a path may duplicate
measurement; there is no file lock. Architecture metadata detects changes in
the supported layers' geometry configuration. Older metadata is regenerated.
Use a separate path for each model configuration, and invalidate caches when
changing custom forward behavior that metadata cannot describe.

## Responsibilities

`StreamingConstructor` handles temporary preprocessing, callbacks and restoration.
`StreamingEngine` handles geometry installation, tiled forward, and replay.
`StreamingCNN` is an alias of the engine.

Model factories return engines directly. Lightning accepts only
`engine_factory=`. Historical wrapper imports and wrapper checkpoint loading
have been removed; engine checkpoints should use the current engine hierarchy.
