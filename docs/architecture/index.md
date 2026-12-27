# How an image moves through the engine

Lightstream prepares the model once, chooses tile origins for each new image and records the origins for delayed backpropagation. Use `torch.inference_mode()` if you only need the prediction. For training, give the engine the gradient of each public output.

## Trace one image

This CUDA example returns a dense feature map and a masked channel mean. One public gradient has a spatial grid, the other has one value per channel. Both contribute to the same convolution.

```python
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.reducers import MeanReducer


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = MeanReducer()

    def forward(self, image, mask=None):
        values = self.features(image)
        return values, self.pool(values, mask=mask)


with torch.device("cuda"):
    model = TwoHeads().double().eval()

engine = prepare_streaming(
    model, tile_size=32, normalize_on_gpu=False, copy_to_gpu=False, verbose=False
)
image = torch.randn(1, 3, 67, 83, device="cuda", dtype=torch.float64)
mask = torch.ones(67, 83, device="cuda", dtype=torch.bool)
mask[0] = False

with torch.no_grad():
    dense, pooled = engine(image, mask=mask)
assert dense.shape == (1, 4, 67, 83)
assert pooled.shape == (1, 4, 1, 1)
torch.testing.assert_close(pooled, dense[:, :, 1:].mean((-2, -1), keepdim=True),
                           rtol=1e-9, atol=1e-11)

engine.backward(image, (torch.ones_like(dense), torch.ones_like(pooled)))
bias = dict(engine.stream_module.named_parameters())["features.bias"]
torch.testing.assert_close(bias.grad, torch.full_like(bias, 5562.0),
                           rtol=1e-9, atol=1e-11)
```

For each channel, the dense loss supplies one unit for every pixel, or `67 × 83 = 5561`. The masked mean supplies `1 / (66 × 83)` for each included pixel, adding exactly one more unit to the bias gradient. A mask incorrectly applied to both heads would drop 83 contributions per channel.

## Three stages

```text
1   Native model + operator rules + tile size
    │  trace calls → validate cache or derive geometry → install layers
    ▼
    Prepared engine ─────────────────────────── reuse across images
    │
2   Image + optional mask
    │  bind full sizes → plan origins → evaluate and stitch tiles
    ├── inference mode → return outputs and close image
    ▼
    Public outputs + pending traversal ──────── release if discarded
    │
3   Matching image + public output gradients
    │  map heads → replay recorded origins → accumulate gradients
    ▼
    Close image and return to idle
```

| Stage | Start here | Source definitions |
| --- | --- | --- |
| 1. Prepare | [Public factory](../modules/preparation.md), [geometry operators](../api/geometry.md) | [prepare_streaming](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/streaming.py), [prepare and _prepare_analytical](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/_streaming_setup.py), [InstallationTransaction](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/preparation.py) |
| 2. Plan and stitch | [ImageTilePlan and tile callbacks](../api/layers.md), [engine forward](../modules/scnn.md) | [bind_image](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/planning.py), [assemble_outputs](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/tiled_forward.py), [OutputAssembly](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/assembly.py) |
| 3. Replay and release | [Gradients and saliency](../modules/scnn.md#saliency-and-input-gradients), [reducer replay](../modules/reducers.md) | [map_gradients and replay_heads](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/tiled_backward.py), [ForwardState](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/state.py), [LifecycleBindings](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/lifecycle.py) |

The [engine implementation](https://github.com/DIAGNijmegen/lightstream/blob/refactor/lightstream/core/engine/streaming_engine.py) calls these components in order. The paths below start at `lightstream/`.

## Prepare the model

1. `streaming.py` accepts a model or invokes its factory. `core/analytical_geometry/tracer.py` follows its wiring with FX proxies. `core/registry.py` resolves module types, function objects and method names. Each invocation has an ID, even when two invocations use the same weights.
2. `core/analytical_geometry/binding.py` binds arguments and constants to calls. The tracer records the public output structure and expands reducer inputs into internal spatial heads. The [external operator guide](../developer_guide/extensions.md) explains when to trace through a composite and when to declare a leaf.
3. On a miss, `forward.py` in the same directory propagates feature sizes, stride, doubled origin and invalid borders. `backward.py` maps retained output regions back to their dependencies. `alignment.py` finds a positive step compatible with all heads. An unsupported operation or an interior too small for one aligned step stops preparation.
4. `core/engine/preparation.py` validates shared registrations before constructing replacements. It installs the specialized layers as a transaction. The engine keeps the installed root, geometry, hook handles and callback bindings. A layer failure restores registrations and surfaces the installation error. Use the returned root through the engine, since the root itself may be replaced.

### Who owns the cache?

The caller owns a supplied dictionary. The engine's `get_tile_cache()` returns a copy. `core/analytical_geometry/cache_fingerprint.py` identifies the graph and its rules. `cache.py` validates the schema, fingerprint, plan and digest. A hit still traces the native graph and binds the live providers used to evaluate sizes. The persisted plan contains data only. It can outlive every model instance that used it.

`_tile_cache_store.py` handles file replacement. With coordinated preparation rank zero reads or publishes the file. Peers bind it against their own graphs. Publication waits for successful installation on every rank. An incompatible plan in ordinary mode is regenerated. Strict reuse fails before installation. Use [the cache guide](../modules/preparation.md) for stale data, migration and callback ordering.

## Plan and stitch one image

`core/engine/planning.py` takes the full NCHW extent and the installed geometry. The bound providers evaluate full head sizes once. The planner records a row-major traversal in input pixels. Its regular step is the largest supported common step after alignment. At the bottom and right edges, the last start moves onto the required lattice near the far boundary. Very small images can use a clipped tile at zero.

For the example above the padded convolution loses one output on each artificial side. A 32-pixel tile advances by 30. Along width 83 the starts are 0, 30 and 51. The middle tile owns columns `[31, 61)`. The last has reliable results from 52 onward but only writes `[61, 83)`. Local columns `[10, 32)` supply that final crop. The right edge keeps its real padding. The [three-convolution example](../concepts/cnn_walkthrough.md#shift-the-last-tile) shows the same calculation with a wider halo.

`core/engine/tiled_forward.py` evaluates tiles without retaining their autograd graphs. `assembly.py` uses head-specific strides and ownership to write each dense coordinate once. A reducer receives its owned positions and their selection mask. The adapter merges statistics before emitting one tensor. `core/outputs.py` restores the public tuple, list or dictionary. Within a dictionary, the flattening order uses sorted keys.

## Replay the recorded tiles

The image can wait while an external loss differentiates its own graph. Pass the original image, a matching gradient structure and, optionally, the unchanged mask to `engine.backward`. The pending state remembers the mask when you omit it. Keep parameters and mode fixed between traversals.

`core/engine/tiled_backward.py` validates public paths and shapes, then fills the internal gradient slots. A dense gradient is cropped to owned queries. A pooled gradient is expanded using the adapter's image-wide statistics and the same valid domain. The engine replays the saved starts in forward order. PyTorch differentiates each recomputed tile while its callbacks are active. Specialized layers apply dependency bounds in their own grids.

An input can influence two different owned outputs in adjacent tiles. Both derivatives count. `core/engine/saliency.py` adds each normalized tile's input derivative at its input origin. The [gradient calculation](../concepts/cnn_walkthrough.md#add-the-two-input-gradients) illustrates the difference between selecting outputs and summing input contributions.

## State lifetime

| Owner | Created | Released |
| --- | --- | --- |
| Operator registry and providers | When you create the registry | Registry copies share providers. A bound plan can retain the size providers for the engine's lifetime. |
| Engine and installation transaction | After plan validation | `disable()` restores native layers. `enable()` installs and binds again. Change registrations only while idle. |
| `ForwardState` and `ImageTilePlan` | On accepting an image | Successful inference, completed replay, explicit release or traversal failure closes the image. |
| Reducer statistics and mask views | On binding the image and evaluating the first tile | Cleanup releases each adapter's run data, including partial runs. |
| Tile tensors and autograd context | At a tile invocation | Forward drops temporary payload references. Replay holds the tile through its own backward. |
| Results and accumulated gradients | During assembly and replay | The caller owns returned results and clears parameter gradients. Copy a finished saliency map before starting the next image. |

A detached image can still be replayed. `torch.no_grad()` leaves the traversal pending. `torch.inference_mode()` closes it at the end of forward. Call `engine.release_slide_state()` to discard an unwanted replay. A second unrelated forward or an installation change during a pending image raises `RuntimeError`. The engine permits a narrow repeat read for an unchanged evaluation under `no_grad` when it can verify source, mask and execution state.

## Callback order and cleanup

Installation scans the layer tree once to bind optional callbacks. A layer can implement only the scopes it needs. Each callback pair sees the same plan or tile context.

```text
begin_image(plan)
  begin_pass(plan, "forward")
    begin_tile(context) → evaluate and assemble → end_tile(context)
  end_pass(plan, "forward")
  [inference or explicit release can end the image here]
  begin_pass(plan, "backward")
    begin_tile(context) → recompute and differentiate → end_tile(context)
  end_pass(plan, "backward")
end_image(plan)
```

The two tile lines repeat once per recorded origin. Each invocation gets a fresh context. Participants on that invocation share it. The zero-based index identifies the same location on replay. The immutable input box stores `(y, height, x, width)` in input pixels. Edge flags use `(left, top, right, bottom)`. A short physical image can clip the slice inside the planned box. Save the invocation's coordinates in its autograd context when backward needs them.

Callbacks begin in binding order. Ends run in reverse order for scopes that opened successfully. An end-only participant enters when reached. If a begin raises, its end is skipped and earlier participants unwind. An error during cleanup leaves the original traversal exception primary. Without an earlier failure the first cleanup error propagates after the other ends have run.

### Recover from a failed pass

An input mismatch detected before replay leaves the original pending image available for correction. Restoring an unmodified matching copy requires equal values, device, dtype and shape. Mutating the recorded source or mask invalidates its version counter. If you have lost it, release the image and start over.

Gradient structure and shape checks run after the transition to backward. An error there or during tile replay closes the image and consumes the pending state. Clear partial parameter gradients, repeat forward and supply the corrected gradients. `ForwardState.close` unwinds the cleanup stack and clears retained references even when cleanup itself raises. A spatial-only compatibility path can plan backward without a recorded forward. A reducer requires its matching statistics.

For a new callback, see the [specialized layer contract](../api/layers.md) and [external implementation](../developer_guide/extensions.md). For training integration, see [Lightning and manual replay](../modules/classification.md).
