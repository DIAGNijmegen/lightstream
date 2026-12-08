# Custom models

Use `lightstream.prepare_streaming` for a plain PyTorch loop. For Lightning,
subclass `lightstream.pl.LightningStreamingModule`, or use
`lightstream.pl.StreamingClassifier` for classification. Preparation returns a
`StreamingEngine` inheriting `torch.nn.Module`; the Lightning adapter and template inherit
`lightning.LightningModule`.

The [interface guide](interfaces.md) shows a complete PyTorch training step,
the Lightning factory pattern, and when distributed preparation happens.

## Model prerequisites
Before implementing a streaming version of your model, make sure that the following conditions hold:

- Your model is at least partly a CNN
- Within the CNN, fully connected layers or global pooling layers are not used. This also means it should not have Squeeze and Excite (SE) blocks, since these are global operations, rather than local.
    - Most normalization layers are not streamable during training because they can depend on spatial or other global context to calculate statistics such as means and standard deviations. If your model contains such normalization layers, they must be set to `eval()` both during inference **and** training. During inference, frozen means and standard deviations can be applied tile-wise.
    - `ChannelLayerNorm` is the supported exception for trainable normalization in streamed CNNs. It normalizes only the channel dimension independently at each spatial position, so it does not mix information across height or width locations.
    - Raw `torch.nn.LayerNorm` (`nn.LayerNorm`) is not automatically converted because its `normalized_shape` may include spatial dimensions. Use `ChannelLayerNorm(num_channels)` when you want per-position channel normalization that SCNN can convert automatically to `StreamingChannelLayerNorm`.

```python
import torch.nn as nn

from lightstream.core.layers import ChannelLayerNorm

num_channels = 64
streamable_block = nn.Sequential(
    nn.Conv2d(3, num_channels, kernel_size=3, padding=1),
    ChannelLayerNorm(num_channels),
    nn.GELU(),
)
```


## Splitting a model

Prepare the local backbone with `prepare_streaming` and keep global pooling and the
classification head outside it. Use the stitched feature gradient to replay
backbone tiles with `engine.backward(image, features.grad)`. The Lightning
classification template performs this step for you.

For your own Lightning subclass, pass `engine_factory` returning a prepared engine
and implement your task's loss, optimizer, accumulation and synchronization.
If you override `setup`, call `super().setup(stage)`. If you override a start
hook (`on_train_start`, `on_validation_start`, `on_test_start`, or
`on_predict_start`) or `on_train_epoch_start`, call the corresponding parent
hook so device, dtype and frozen normalization settings are applied.

## Constructor and engine

`StreamingConstructor` sits below the preparation API. On a cache miss it
replaces unsupported leaf layers temporarily with identities, runs the
before-initialization callbacks, measures geometry through `StreamingEngine`,
restores original layers and weights, and runs the after-initialization
callbacks. Supported local layers, reducers, channel normalization and layer
scaling are retained. Compatible cached geometry skips this preprocessing and
both callback lists. The engine executes the tiled forward and backward passes;
`StreamingCNN` remains an alias of the engine.

Pass constructor options such as `statistics_on_cpu`, `normalize_on_gpu`,
`mean`, `std`, `saliency`, `add_keep_modules`, and the two callback lists as
keyword arguments to `prepare_streaming`. A backbone factory can defer model
construction until coordinated preparation. Named model factories keep their
family-specific callbacks and preserved layers inside shared helpers. See the
[constructor reference](../modules/constructor.md) for the full interface.

## Saliency and input gradients

The `saliency=False` default affects only collection of the input gradient; it
does **not** disable parameter gradients or parameter training. Use
`saliency=True` when a production run needs `StreamingEngine.backward` to assemble
an input `saliency_map`. Select this at construction time rather than mutating
`gather_input_gradient` after input-gradient hooks have been installed. See
[Saliency and input gradients](../modules/scnn.md#saliency-and-input-gradients)
for the complete mode table and lifecycle guidance.

The gradient-comparison scripts print a concise summary and collect input
gradients by default, while keeping expensive assembly diagnostics off. Add
`--verbose` (for example, `python examples/compare_grad_resnet.py --verbose`)
to print every parameter comparison. Their synchronized backbone timings
exclude the loss derivative. These examples report diagnostics without
enforcing tolerances; the specialized NAT comparison exits with a failure
status when its configured tolerances are exceeded. GeM and NAT retain
specialized comparison flows.

```bash
# Ordinary comparison with production saliency parity.
python examples/compare_grad_sshr.py

# Detailed raw/grad_lost/ownership characterization.
python examples/compare_grad_sshr.py --diagnose-saliency-assembly

# Disable input-gradient gathering and comparison entirely.
python examples/compare_grad_sshr.py --no-input-grad
```

The same modes are available for the ResNet and TestNet comparisons:

```bash
python examples/compare_grad_resnet.py
python examples/compare_grad_resnet.py --diagnose-saliency-assembly
python examples/compare_grad_resnet.py --no-input-grad

python examples/compare_grad_testnet.py
python examples/compare_grad_testnet.py --diagnose-saliency-assembly
python examples/compare_grad_testnet.py --no-input-grad
```

Full-resolution saliency and diagnostic candidate maps scale with the complete
NCHW input tensor. A float64 RGB 4608 Ã— 4608 map is approximately 486 MiB;
detailed diagnostics may allocate several such maps. Diagnostic candidate and
write-count maps are not allocated during ordinary training.
