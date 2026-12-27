# Image classification with Lightning

This single-GPU example performs one optimizer step with a two-class linear head. Install [Lightning](../getting_started/installation.md) and run the complete block as a script. The dataset contains one synthetic example and requires no downloads.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if not torch.cuda.is_available():
    raise SystemExit("The Lightning example requires CUDA")

from lightning.pytorch import Trainer
from lightstream import prepare_streaming
from lightstream.pl import StreamingClassifier


def make_engine():
    if not torch.cuda.is_available():
        raise RuntimeError("The training worker requires CUDA")
    with torch.device("cuda"):
        backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
    return prepare_streaming(backbone, tile_size=32, normalize_on_gpu=False)


if __name__ == "__main__":
    images = torch.randn(1, 3, 65, 71)
    labels = torch.tensor([1])
    batches = DataLoader(TensorDataset(images, labels), batch_size=1)
    with torch.device("cuda"):
        head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    classifier = StreamingClassifier(
        engine_factory=make_engine,
        head=head,
        loss_fn=nn.CrossEntropyLoss(),
        accumulate_grad_batches=1,
    )
    trainer = Trainer(
        accelerator="gpu", devices=1, max_steps=1, precision="32-true",
        logger=False, enable_checkpointing=False, enable_model_summary=False,
    )
    trainer.fit(classifier, train_dataloaders=batches)
    assert trainer.global_step == 1
```

The loader returns floating-point RGB images and integer class indices. Lightning transfers the batch to the selected GPU. The backbone emits eight spatial channels. Average pooling collapses the image dimensions, and the head returns two logits per image. The classifier calls manual backward for the loss, passes the feature gradient to the engine and updates both parameter groups with AdamW.

## Pool a TestNet score

The TestNet classifier already returns an attention-pooled scalar per image. A binary task can use this logit directly with a matching floating-point target and `BCEWithLogitsLoss`. Its spatial sibling returns a dense logit map for [segmentation](segmentation.md).

The gate uses `nn.Tanh` in one branch and `nn.Sigmoid` in another. The default analytical registry lacks the Tanh rule. The named `streaming_testnet` constructor therefore needs an extension before preparation can succeed. Supply a private pointwise rule for that stateless activation and a stable module fingerprint. Follow the [extension recipe](../developer_guide/extensions.md) for registry scope and cache tests. In the native head, the reducer detaches the attention weights, so only the classifier path contributes parameter gradients through the shared features.

## Substitute a backbone

Start with the [ResNet recipe](../models/resnet.md) for fixed BatchNorm statistics. Change the head's input width to 512 for ResNet-18 or ResNet-34 and 2048 for ResNet-50 with standard widths. Use a valid larger tile and a matching input transform. A pretrained backbone still needs a trained classification head.

Use `lightstream.pl.LightningStreamingModule` directly for a task with multiple outputs or an arbitrary reducer mask. Implement the training step and optimizer policy, call the parent setup hook and replay the gradients of the public outputs. See [training with multiple heads](segmentation.md).

The repository's `examples/camelyon.py` illustrates a whole-slide dataset. Check its local data paths and optional dependencies before adapting it. See [trainer options](trainer_options.md) for accumulation and distributed caveats or [the PyTorch loop](interfaces.md) for explicit replay.

## TestNet reference

See the [TestNet factories](../api/models.md#testnet) for feature and segmentation outputs.
