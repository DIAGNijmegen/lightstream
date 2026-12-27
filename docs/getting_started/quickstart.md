# First prediction and training step

This example compares all pixels of a streamed prediction with the same PyTorch network on the entire image. Then it trains the streamed network for one step. Use a [CUDA installation](installation.md) and run the complete block in a fresh interpreter. The weights and data are synthetic.

```python
from copy import deepcopy

import torch
from torch import nn

from lightstream import prepare_streaming


if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for this example")

torch.manual_seed(45)
with torch.device("cuda"):
    native = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 1, 1),
    ).double().eval()

engine = prepare_streaming(
    deepcopy(native), tile_size=32, normalize_on_gpu=False, copy_to_gpu=False
)
image = torch.randn(1, 3, 67, 83, device="cuda", dtype=torch.float64)
with torch.inference_mode():
    expected = native(image)
    prediction = engine(image)
    torch.testing.assert_close(prediction, expected, rtol=1e-9, atol=1e-11)
    print(tuple(prediction.shape))

engine.train()
optimizer = torch.optim.SGD(engine.parameters(), lr=0.01)
optimizer.zero_grad(set_to_none=True)
with torch.no_grad():
    stitched = engine(image)
scores = stitched.detach().requires_grad_()
loss = scores.square().mean()
loss.backward()
engine.backward(image, scores.grad)
assert all(parameter.grad is not None for parameter in engine.parameters())
optimizer.step()
print(loss.item())
```

Expect `(1, 1, 67, 83)` and a scalar loss. The first convolution preserves size with one pixel of padding. On each interior tile the outermost outputs lack a neighbor, leaving 30 usable rows and columns. For the 83-pixel width, the last 32-pixel crop begins at column 51 instead of 60. The full-image comparison checks that shifted seam too. FP64 makes small changes in accumulation order visible. The example uses its own fixed bounds and treats a failed comparison as an error.

## Why training uses two backward calls

1. The tiled forward retains the image and traversal for replay. PyTorch sees the stitched scores as a new leaf when you enable gradients on the detached tensor.
2. `loss.backward()` computes the derivative with respect to those scores. A separate head would receive its own gradients here.
3. `engine.backward` replays each tile and adds its contributions to the network's parameter gradients. Update weights only after replay.

Keep the image, mask, weights and execution modes fixed between passes. Use `torch.inference_mode()` for prediction alone. A forward under `torch.no_grad()` keeps replay available. If you discard that result, call `engine.release_slide_state()` before starting another image.

## If preparation or prediction fails

| Symptom | What to check |
| --- | --- |
| CUDA guard exits | Check the selected interpreter, PyTorch build and visible device in [installation](installation.md). |
| No valid tile step | Increase the tile width in input pixels. Borders consume part of every tile. |
| Alignment error | Read `engine.required_input_alignment` in height, width order. Pad to valid multiples and track the original extent for cropping or masking. |
| Unsupported FX call | Examine the reported operator. Use fixed BatchNorm statistics, deterministic layers and known local operations. Follow the [custom model tutorial](../tutorials/custom_models.md) for private rules. |
| Prediction differs in scale | Check the [input range](../tutorials/dataloading.md) and apply normalization exactly once. |

For a diagram of ownership, see the [worked CNN](../concepts/cnn_walkthrough.md). Continue with [classification](../tutorials/classification.md), [dense maps and masks](../tutorials/segmentation.md) or [model preparation and caching](../modules/preparation.md).

To check the last tile without running the network again, follow [the planning checks](../testing.md#check-the-grid-without-running-a-model).
