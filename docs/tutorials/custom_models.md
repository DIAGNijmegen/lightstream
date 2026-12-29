# Prepare a custom PyTorch model

Start with a model built from ordinary PyTorch layers. Lightstream can trace through your own Python modules when it knows how to tile the operations inside them. This example trains a small residual block with channel-only normalization.

## Train one image

Use a CUDA installation. The guard precedes both model construction and preparation. The input is already a floating-point CUDA tensor in model units, so the engine leaves its values unchanged.

```python
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.layers import ChannelLayerNorm


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = nn.Conv2d(3, 3, 3, padding=1)
        self.norm = ChannelLayerNorm(3)

    def forward(self, image):
        features = self.norm(self.filter(image))
        return image + features * torch.sigmoid(features)


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    model = Block().double().train()

engine = prepare_streaming(
    model, tile_size=32, normalize_on_gpu=False, copy_to_gpu=False
)
optimizer = torch.optim.SGD(engine.parameters(), lr=1e-3)
image = torch.randn(1, 3, 65, 73, device="cuda", dtype=torch.float64)
optimizer.zero_grad(set_to_none=True)
with torch.no_grad():
    output = engine(image)
features = output.detach().requires_grad_()
loss = features.square().mean()
loss.backward()
engine.backward(image, features.grad)
optimizer.step()
```

The loss lives outside the tiled network. PyTorch differentiates it with respect to the stitched features. The engine replays the same tiles with those derivatives to update the backbone's parameter gradients. Leave the image and model weights unchanged between passes. For inference only, wrap the engine call in `torch.inference_mode()` and omit the optimization step.

## Decide where to split the model

| What an output reads | Where to put the operation |
| --- | --- |
| The current position or a supported bounded neighborhood | Inside the prepared model. Check the [tile geometry](../tiling_systems.md) for receptive width, stride and alignment. |
| A compact statistic of the whole feature map | Use a [terminal reducer](../modules/reducers.md) if its statistics can be combined across tiles. |
| Global context needed by every local query | Split at the stitched feature map. Apply global pooling, a classifier or the global block outside the tiled backbone. |

For a classifier, replace the example's loss with a pooling layer, classifier and loss on `features`. Include the classifier's parameters in the optimizer. Differentiate the loss first and pass `features.grad` to replay. A squeeze-and-excitation block that feeds a global mean back into a spatial branch needs a different split. Simply declaring it pointwise would change its predictions.

## Check locality before tracing

- A per-pixel transform can mix channels. `ChannelLayerNorm` normalizes channels independently at each pixel. For `nn.LayerNorm`, put channels last and normalize that trailing channel dimension alone. Normalizing height or width mixes locations and is rejected during preparation. Epsilon, optional affine parameters, disabled bias, frozen parameters, and hooks are retained. For `LayerScale`, use a scalar or a shape that broadcasts only along channels, such as `(1, C, 1, 1)` for NCHW or `(C,)` for NHWC. A custom `forward` on the inner `ChannelLayerNorm.norm` is not supported.
- Use BatchNorm with tracked running statistics. Preparation freezes statistics and affine parameters for both passes. A parent `train()` call keeps these layers fixed. Direct changes to their mode or affine gradient flags can interrupt replay. Keep stochastic operations such as dropout in a supported deterministic mode for replay.
- Put shape-independent decisions in configuration. A Python branch on `image.sum()` cannot be decided by an FX proxy. Changing the cache cannot make the branch traceable.
- Keep a terminal reducer at a distinct public output. For a dictionary, tuple or list, supply gradients with the same keys, container types and tensor extents. A reducer's hidden value and attention maps remain internal. Pass `mask=mask` at forward and reuse the stored mask by omitting it in backward.

The block above expands into a convolution, normalization, sigmoid, multiplication and addition. The two references to `features` share one intermediate. Forward validity must hold on both branches. Replay adds the gradients of both uses.

## When a module needs a rule

Look at the first unsupported FX call. A transparent composite can often be expressed using supported calls. A local operation that must remain opaque needs a registered leaf and an explicit provider. A changed output size also needs a size rule. An execution-time change needs a specialized layer only when the native operator cannot perform the required tiled work.

Follow the [external extension recipe](../developer_guide/extensions.md) for a private registry, an axis validator, custom sampling, a tile-aware layer and a masked reducer. The [CNN walkthrough](../concepts/cnn_walkthrough.md) shows how a declaration affects a shifted seam. Use the [preparation guide](../modules/preparation.md) for cache reuse and diagnostics.

## Integrate with Lightning

For a supported backbone, a named factory such as `streaming_resnet18` already prepares an engine. For your own backbone, pass an `engine_factory` to `lightstream.pl.LightningStreamingModule` so preparation happens during `setup()`. The adapter and `lightstream.pl.StreamingClassifier` inherit from Lightning. The direct PyTorch engine inherits from `torch.nn.Module`.

In a custom subclass, implement the task loss, optimizer, accumulation and synchronization. If overriding `setup`, call `super().setup(stage)`. Preserve the parent start hooks for device, precision and frozen normalization settings. See the [interface tutorial](interfaces.md) for both training styles.

## Collect input gradients

`saliency=False` leaves trainable parameter gradients enabled. Request `saliency=True` at preparation to assemble the CPU `saliency_map` during replay. Hooks are bound during setup, so changing a flag later cannot install them. Coverage diagnostics need additional full-resolution storage. See [saliency and input gradients](../modules/scnn.md#saliency-and-input-gradients) for the mode table and map lifetime.
