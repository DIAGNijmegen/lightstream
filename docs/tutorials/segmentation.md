# Dense segmentation and masked image scores

Use a dense output when you have per-pixel targets. A terminal reducer can also produce a score for a selected region. This example evaluates a segmentation loss over the whole map and a second loss over just the selected pixels. Run the complete block on CUDA.

```python
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.reducers import MeanReducer


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Conv2d(3, 1, 3, padding=1)
        self.pool = MeanReducer(accumulator_dtype=torch.float64)

    def forward(self, image, mask=None):
        scores = self.logits(image)
        return {"dense": scores, "region": self.pool(scores, mask=mask)}


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    model = TwoHeads().double()
engine = prepare_streaming(model, tile_size=32, normalize_on_gpu=False)
image = torch.randn(1, 3, 67, 83, device="cuda", dtype=torch.float64)
mask = torch.zeros(67, 83, device="cuda", dtype=torch.bool)
mask[9:52, 12:70] = True
target = (image[:, :1] > 0).double()
optimizer = torch.optim.SGD(engine.parameters(), lr=0.01)
optimizer.zero_grad(set_to_none=True)
with torch.no_grad():
    output = engine(image, mask=mask)
    assert output["dense"].shape == (1, 1, 67, 83)
    assert output["region"].shape == (1, 1, 1, 1)
    selected = output["dense"][:, :, mask].mean()
    torch.testing.assert_close(output["region"].squeeze(), selected)

dense = output["dense"].detach().requires_grad_()
region = output["region"].detach().requires_grad_()
pixel_loss = nn.functional.binary_cross_entropy_with_logits(dense, target)
loss = pixel_loss + region.square().mean()
loss.backward()
engine.backward(image, {"dense": dense.grad, "region": region.grad})
assert model.logits.weight.grad is not None
optimizer.step()
print(tuple(dense.shape), tuple(region.shape))
```

The rectangle includes rows 9–51 and columns 12–69. The scalar is the mean of the 2,494 selected logits, including positions across seams. The reducer accumulates a sum and count across owned pixels. Dividing the sum by the count once gives the correct weight to a partially masked final tile. An all-false mask gives zero for `MeanReducer`. Other reducers define their own empty-mask behavior.

## Place a mask on the correct grid

A mask selects sites for a reducer. The dense loss above still supervises every pixel. For a dense loss restricted to that rectangle, compute the loss with `reduction="none"`, select valid entries on the dense grid and define what should happen for an empty selection.

- A shared Boolean `(H, W)` mask works for a single output domain. Use `(N, H, W)` or `(N, 1, H, W)` for sample-specific regions.
- At stride two, a 128 × 160 image can produce a 64 × 80 feature map. Pass a mask on that grid, or enable `mask_resize=True` on the reducer for nearest resizing from the original mask. Each reducer uses its full domain before tile slicing.
- The model forwards the mask directly to a terminal reducer. The engine retains it through replay. Keep the tensor unchanged. Omitting `mask` during backward reuses the recorded mask.

## Replay several heads

Match the public container, keys, shapes and upstream gradients. Supply explicit zero tensors for unused public outputs. A coarse map, an upsampled map and a pooled score can share an encoder. The pooled score's internal payload belongs to its feature grid, while the public result can be 1 × 1. Replay adds the contributions from all three outputs to the encoder. See [reducers](../modules/reducers.md) for multi-input heads and [the engine API](../modules/scnn.md) for replay.

## Choose a segmentation model

The classification and segmentation TestNet builders offer different heads. For a CUDA host, this independent example shows the decoder's dimensions on a shifted final tile.

```python
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

from lightstream.models import streaming_testnet_segment


with torch.device("cuda"):
    engine = streaming_testnet_segment(tile_size=128, normalize_on_gpu=False)
engine.eval()
image = torch.rand(1, 3, 168, 200, device="cuda")
with torch.inference_mode():
    logits = engine(image, validate_input_alignment=True)
    assert logits.shape == (1, 1, 168, 200)
    print(tuple(logits.shape))
```

The TestNet decoder is available from `lightstream.models`. Its factory accepts `tile_size` in input pixels and defaults to zero RGB mean and unit standard deviation. For the other families, import `WSS` and `WSSSpatial` from `lightstream.models.segment.model`, or `SSHR` and `SSHRSpatial` from `lightstream.models.sshr.model`.

| Model | Public result | Constraint |
| --- | --- | --- |
| `streaming_testnet_segment` | One full-resolution logit channel | Use image and tile dimensions divisible by eight. The decoder uses three fixed ×2 upsampling stages. |
| `WSSSpatial` | Three input-resolution maps and their weighted combination | The fixed decoder expects the channel counts of ResNet-18 or ResNet-34. Use multiples of 16. |
| `WSS` | Four pooled scores | The terminal reducers use attention pooling with detached attention weights. |
| `SSHRSpatial` | Four native-scale logits and a fused logit map | The deepest stride is 32 and local pooling spans eight deep cells. Check the full alignment and select a sufficiently large tile. |
| `SSHR` | Five pooled scores | Each terminal mean uses FP64 accumulation and mask resizing. |

Use the names `streaming_wss` and `streaming_sshr` for the terminal reducer variants. The WSS and SSHR encoders contain BatchNorm. Build an evaluation-mode native model before preparation, as in [the ResNet guide](../models/resnet.md), and check the graph's registered operations. The named wrappers build their own encoders and can encounter training-mode validation before returning. For WSS, choose `weights=None` to avoid downloading weights. For dense supervision choose the spatial variant so the decoder maps remain visible.

The SSHR wrapper forwards `reducer_accumulator_dtype`, but the model currently constructs each mean with `torch.float64`. WSS passes the requested precision to all four reducers. Both wrappers accept the strings `resnet18`, `resnet34`, `resnet50` and `resnet101` at the encoder boundary. Only the two smaller encoders match the current WSS decoder channel counts.

## Factory reference

::: lightstream.models.testnet.factories.streaming_testnet_segment

::: lightstream.models.segment.factories.streaming_wss

::: lightstream.models.sshr.factories.streaming_sshr
