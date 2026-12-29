# StreamingClassifier

Use this Lightning template when the streamed backbone returns one feature tensor. The head consumes that tensor and returns logits. A task with several spatial heads or a separate attention mask can implement its own training step on [LightningStreamingModule](preparation.md#lightning-adapter).

## Defer preparation until setup

This CUDA example needs Lightning. It constructs a classifier and checks its prediction shape without downloading weights. Training jobs let the Lightning trainer call `setup` after strategy initialization. The explicit setup call here makes the single-device example self-contained.

```python
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.pl import StreamingClassifier


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")


def build_engine():
    with torch.device("cuda"):
        model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.ReLU()).double().eval()
    return prepare_streaming(
        model, tile_size=16, normalize_on_gpu=False, copy_to_gpu=False, verbose=False
    )


with torch.device("cuda"):
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2)).double()
    classifier = StreamingClassifier(
        engine_factory=build_engine, head=head,
        loss_fn=nn.CrossEntropyLoss(), accumulate_grad_batches=1,
    )

classifier.setup("predict")
classifier.cuda().eval()
image = torch.randn(1, 3, 35, 41, device="cuda", dtype=torch.float64)
with torch.inference_mode():
    assert classifier(image).shape == (1, 2)
```

The root package and `lightstream.pl` expose the same classifier and adapter classes. The adapter calls the zero-argument factory once after a successful setup. Accessing `stream_network` before setup raises `RuntimeError`. A factory returning an incompatible object raises `TypeError`. After a failed factory call, correct the cause and retry setup.

## Follow one training step

1. The adapter binds the execution device and precision at the Lightning start hooks. The engine freezes BatchNorm during preparation and keeps it fixed when Lightning requests training mode.
2. The classifier unpacks an image and a target. It streams the image and makes the stitched feature tensor a leaf for the classification head.
3. It divides the loss by the accumulation interval and differentiates the head. `StreamingClassifier.backward_streaming` accepts this scaled loss, the image and the stitched features. It passes the feature gradient to the engine. The base adapter's method instead accepts an image, the public gradient and an optional mask.
4. The classifier averages available gradients across distributed workers and steps and clears the optimizer at the configured batch boundary. Its template uses AdamW. The training hook returns the scaled loss tensor.
5. Validation releases the pending traversal before computing the head loss. If you call the classifier directly and discard its output outside inference mode, call `classifier.stream_network.release_slide_state()`.

With multiple ranks, select each rank's CUDA device before building its model. Supply the same preparation options and cache source on all ranks. Keep the factory picklable when a strategy needs to serialize the adapter. See [distributed preparation](preparation.md#coordinate-workers) and [the replay lifecycle](../architecture/index.md#state-lifetime).

## Classifier reference

::: lightstream.pl.classification.StreamingClassifier
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["__init__","forward","forward_head","training_step","backward_streaming","validation_step","configure_optimizers"]
