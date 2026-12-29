# Streaming CNN layers

For an end-to-end CUDA example with one dense and one pooled prediction, start with [trace one image](../architecture/index.md#trace-one-image). Call the returned engine as a PyTorch module. Differentiate the external loss with respect to the stitched results, then give those derivatives to `engine.backward`.

## Choose an entry point

| Starting point | Entry point | Geometry |
| --- | --- | --- |
| A native model or zero-argument factory | [`lightstream.prepare_streaming`](preparation.md) | FX trace and analytical plan |
| A caller using constructor options and an in-memory cache | [`StreamingConstructor`](constructor.md) | Same analytical delegate |
| A caller with a prepared engine | `engine(image)`, then `engine.backward(image, grad)` for training | Reuse that engine's installed plan |

The engine class is defined in `lightstream.core.engine.streaming_engine`. The names `lightstream.core.engine.StreamingEngine` and `lightstream.core.scnn.StreamingEngine` resolve to that class. The historical import `lightstream.core.scnn.scnn.StreamingCNN` also refers to the same class. Use the public factory for analytical geometry and portable plan data.

Direct `StreamingEngine` construction installs an analytical plan locally. When several ranks share a managed cache, initialize the process group before calling `prepare_streaming` on each rank. Only rank zero reads or publishes the shared file. Each worker still binds its own parameters. The [constructor migration](constructor.md#migrating-old-setup-calls) covers direct callers and retired setup options.

### LayerScale for discoverable learned scaling

A learnable per-channel multiplier in NCHW layout needs shape `(1, C, 1, 1)`. The shape `(C,)` aligns with the last axis under PyTorch broadcasting. Use a named `LayerScale` child so the registry can identify the scaling operation and retain the original weight parameter. A zero initial value suppresses a residual branch until the scale learns to open it.

```python
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.layers import LayerScale


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Conv2d(3, 3, 1)
        self.scale = LayerScale((1, 3, 1, 1), init_value=0.0)

    def forward(self, image):
        return image + self.scale(self.branch(image))


with torch.device("cuda"):
    native = Residual().double().eval()
parameter = native.scale.weight
engine = prepare_streaming(
    native, tile_size=16, normalize_on_gpu=False, copy_to_gpu=False, verbose=False
)
assert engine.stream_module.scale.weight is parameter
image = torch.randn(1, 3, 35, 39, device="cuda", dtype=torch.float64)
with torch.inference_mode():
    torch.testing.assert_close(engine(image), image, rtol=0, atol=0)
engine.disable()
assert native.scale.weight is parameter
```

With a pre-existing optimizer, check parameter identity after conversion and after restoration. A matching state dictionary verifies names and values. The optimizer also needs the same live parameter objects. See [layers and installation](../api/layers.md) for the conversion interface.

## Saliency and input gradients

| Preparation options | What replay computes | Storage after success |
| --- | --- | --- |
| `saliency=False` | Gradients for trainable parameters | No full-resolution saliency map |
| `saliency=True` | Parameter gradients and the derivative at the model input | CPU `engine.saliency_map`, same NCHW shape as the source |
| `saliency=True, diagnose_saliency_assembly=True` | The same derivatives and additional coverage evidence | CPU candidate maps, counts and diagnostic records |

Select the mode at preparation, when the engine installs its hooks. An image need not have `requires_grad=True` to request the map. Replay creates a temporary leaf when needed. For an existing differentiable image the engine observes an invocation-specific view. Take a copy of the completed map before evaluating a new image. An abandoned or failed replay cannot supply a completed map.

The derivative is with respect to the tile **after** normalization. For an independent input-gradient comparison pass already normalized floating-point images to both models and use `normalize_on_gpu=False`. If normalization is active, convert a derivative in model units to a raw-pixel derivative by dividing by `255 * std` per channel.

Every owned query contributes to its input halo. [Overlapping gradients](../concepts/cnn_walkthrough.md#add-the-two-input-gradients) add at the original input coordinates. A full NCHW map costs `N × C × H × W × bytes_per_element` bytes. One FP64 RGB image of 4608 × 4608 pixels uses 486 MiB for that map. Diagnostic maps multiply this cost. The `raw` and `production` candidates should match the native input gradient. The `grad_lost` and `ownership` controls show what trimming those contributions would discard.

## Output stride and input-alignment metadata

| Attribute | Meaning |
| --- | --- |
| `output_strides` | Tuple of spatial `(height, width)` strides, in input pixels, in flattened internal head order. |
| `named_output_strides` | Read-only lookup by path. Dictionary keys use dots between levels and sequence indices use brackets. |
| `output_metadata` | Read-only entries with `path`, `stride` and the prepared tile `shape`. A terminal reducer can have several internal paths. |
| `required_input_alignment` | Height and width multiples required by the internal sampling lattice, in input pixels. |

### Input alignment is not output stride

An encoder at stride 8 followed by stride-64 pooling requires a period of 512 pixels. A branch returned at stride 8 still advances eight input pixels per query. When preparing padding, round each input extent up to its lattice multiple. For height `H` and vertical period `a`, the target is `((H + a - 1) // a) * a`. Apply your application's padding and label policy explicitly. The engine can validate the extent through `validate_input_alignment(image)` or the matching forward keyword. Plans requiring aligned input check it automatically.

### Selecting the stride for an output

Find the required path in `output_metadata` and inspect its tile shape. A dense stride-one head can be cropped directly to the original dimensions. After downsampling or resampling, evaluate the head's full-image size rule before cropping. A stride by itself omits origin, padding and integer rounding. Reported spatial metadata for a reducer describes the feature payloads entering the [global reduction](reducers.md). Its public tensor can have extent 1 × 1.

## Engine methods

Call `engine(image)` through PyTorch's module interface. See [state lifetime and failure cleanup](../architecture/index.md#state-lifetime) before deciding when to replay, release or change the installation.

::: lightstream.core.engine.streaming_engine.StreamingEngine
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["forward","backward","release_slide_state","disable","enable","get_tile_cache","load_tile_cache","required_input_alignment","validate_input_alignment","output_strides","named_output_strides","output_metadata"]


## Inspecting a traversal

A prepared engine can describe an image before execution without storing an image
tensor. Pass an NCHW shape to `engine.inspect_image(shape)`. The returned
`inspection.step` is the nominal input-pixel step and iterating
`inspection.plan` yields `(y, x, sides)` in row order. The last origin can
shift to reach the image edge. `inspection.output_sizes` gives the full spatial
extent of each internal head, including reducer inputs; `inspection.strides`
gives the corresponding height-width strides in input pixels. For any yielded entry,
`inspection.windows(y, x, sides)` returns valid half-open
`(top, left, bottom, right)` rectangles in those head grids. These rectangles
can overlap; execution assigns each output position once and applies reducer
masks separately. The windows follow actual tile origins, including shifted edges,
and are reported before ownership and mask exclusions. Inspection evaluates size rules on demand and performs no
model forward or replay.

After a normal forward, `engine.replay_origins` is an immutable snapshot of
the recorded input origins and boundary flags that the matching backward will
replay. Read it before backward or `release_slide_state()`, which consume the
state. Inference-mode forward also releases it. Standalone backward may use a
different historical single-head traversal. The inspection object and origin
snapshot contain no image or output tensors.
