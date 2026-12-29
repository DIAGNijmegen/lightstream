# PyTorch and Lightning interfaces

A classification head often needs a global pooling operation. Put it after the engine so that it sees each stitched feature exactly once. This example trains both the convolution and the head on one synthetic RGB image.

## A plain PyTorch loop

```python
import torch
from torch import nn

from lightstream import prepare_streaming


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GELU())
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))

engine = prepare_streaming(
    backbone, tile_size=32, normalize_on_gpu=False, copy_to_gpu=False
)
optimizer = torch.optim.AdamW([*engine.parameters(), *head.parameters()], lr=1e-3)
image = torch.randn(1, 3, 65, 71, device="cuda")
target = torch.tensor([1], device="cuda")
optimizer.zero_grad(set_to_none=True)
with torch.no_grad():
    stitched = engine(image)
features = stitched.detach().requires_grad_()
logits = head(features)
loss = nn.functional.cross_entropy(logits, target)
loss.backward()
engine.backward(image, features.grad)
assert logits.shape == (1, 2)
assert backbone[0].weight.grad is not None
assert head[-1].weight.grad is not None
optimizer.step()
print(loss.item())
```

The feature gradient has shape `(1, 8, 65, 71)`. Pass that gradient to replay before changing any weights. For dense results the final crop may shift left or up to the image boundary. Several tile computations can contribute to one input gradient. See the [worked CNN](../concepts/cnn_walkthrough.md) for a shifted seam and a replay calculation.

## Choose a preparation route

| Starting point | Entry point |
| --- | --- |
| Native PyTorch module or zero-argument builder | `lightstream.prepare_streaming` |
| Named feature extractor with matching graph and mode | [Model factories](../models/resnet.md) |
| Lightning task with a spatial backbone and separate head | [StreamingClassifier](classification.md) |
| A task with masks or several public heads | [Structured replay](segmentation.md) or a subclass of `lightstream.pl.LightningStreamingModule` |

`prepare_streaming` installs specialized layers in the supplied network and returns a PyTorch module. Copy the native network before preparation if you need an independent reference. The engine exposes parameters to PyTorch optimizers. Save and restore checkpoints against the same prepared hierarchy. Geometry files contain no learned weights.

Use `torch.inference_mode()` for an inference-only call. Use `engine.eval()` for evaluation behavior. Prepared BatchNorm remains frozen in either mode. Gradient tracking determines whether the engine retains replay state. After a recording forward, finish backward or call `engine.release_slide_state()` to discard the image. Keep stochastic operations disabled during replay.

## Transition factories

The named factories remain available during migration from measured preparation. The analytical registry still validates every resolved call. Supply tracked BatchNorm statistics and register a private rule for any unsupported local operation. The PyTorch example above needs no external model family.

## Preparation and cache ownership

Every distributed process chooses its local device, joins the group and calls preparation with the same tile shape, cache policy and source. Pass a builder to defer model construction until the distributed preparation path. Rank zero reads and publishes the geometry file. Each rank resolves its own graph and installs its own layers. A miss computes geometry symbolically on the primary rank. A strict hit reuses the saved plan with current local providers. Peers must participate in the setup collectives even if they have no local file.

Only preparation coordinates this geometry. In a plain PyTorch training loop, define when to synchronize replay and head gradients across ranks. For Lightning, defer the same work with an `engine_factory` and review [trainer options](trainer_options.md).

See [preparation](../modules/preparation.md) for cache invalidation, callback timing and replacement of measured caches with analytical plans. The [engine reference](../modules/scnn.md) describes replay arguments and cleanup.
