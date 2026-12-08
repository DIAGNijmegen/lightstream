# Trainer settings

Lightning manages process launch, device placement, logging and callbacks.
Lightstream prepares streaming geometry during the adapter's `setup()`.

## Multiple GPUs

Pass an `engine_factory` to the Lightning adapter or classifier. Every rank
constructs its model; global rank zero alone measures geometry. The real
two-process setup test exercises `strategy="ddp"` on CPU/Gloo. Choose and test
the DDP strategy appropriate to your task's tiled-backward synchronization;
setup verification does not establish classifier training equivalence.

## Gradient accumulation

`StreamingClassifier` uses manual optimization. Set its
`accumulate_grad_batches` argument and leave the Trainer setting at one.
For custom tasks, the training implementation owns accumulation and optimizer
steps. Frozen normalization layers do not update statistics during training.

## Precision

Select precision through Lightning, for example `precision="16-mixed"`.
The adapter synchronizes the engine's execution dtype with the selected
precision. Tiled replay retains its existing mixed-precision behavior.

## Example

```python
from lightning.pytorch import Trainer

trainer = Trainer(
    accelerator="gpu",
    devices=2,
    strategy="ddp_find_unused_parameters_true",
    precision="16-mixed",
    max_epochs=100,
)
```

Supply the model and loaders to `trainer.fit()`. Native Lightning loggers and
callbacks remain available. See the [interface guide](interfaces.md) for model
construction and the distinction between setup and gradient synchronization.
