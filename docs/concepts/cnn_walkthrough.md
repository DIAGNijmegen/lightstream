# Follow a 32 × 32 tile through three convolutions

Which tile owns output column 55, and how much gradient reaches input column 54? On an 80 × 80 image, the last two tiles can both predict column 54 correctly. We will give that prediction to the earlier tile, give 55 to its neighbor and follow both contributions back through the same three convolutions.

## Compare with native PyTorch

This optional example requires CUDA and a PyTorch installation with Lightstream. It uses double precision for both models. Each 3 × 3 kernel has ones across its middle row on matching channels and zeros elsewhere. That choice makes the derivative easy to check by hand. Preparation uses the kernel dimensions, regardless of the tap values.

```python
import copy

import torch
from torch import nn

from lightstream import analyze_geometry, prepare_streaming


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(3, 3, 3, padding=1)
        self.second = nn.Conv2d(3, 3, 3, padding=1)
        self.third = nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, image):
        return self.third(self.second(self.first(image)))


if not torch.cuda.is_available():
    raise SystemExit("This example requires CUDA")

with torch.device("cuda"):
    reference = Network().double().eval()

with torch.no_grad():
    for layer in (reference.first, reference.second, reference.third):
        layer.weight.zero_()
        layer.bias.zero_()
        for channel in range(3):
            layer.weight[channel, channel, 1, :] = 1

model = copy.deepcopy(reference)
analysis = analyze_geometry(model)
assert analysis.minimum_tile_size == (7, 7)
print(analysis.explain())

tile = (32, 32)
plan = analysis.for_tile(tile, report=print)
engine = prepare_streaming(
    model, tile_size=tile, tile_cache=plan, cache_only=True, copy_to_gpu=False,
    normalize_on_gpu=False, verbose=False,
)
image = torch.ones((1, 3, 80, 80), device="cuda", dtype=torch.float64,
                   requires_grad=True)
tiled = image.detach().clone().requires_grad_()
expected = reference(image)
with torch.no_grad():
    actual = engine(tiled)

grad = torch.zeros_like(expected)
grad[0, 0, 40, 54:56] = 1
expected.backward(grad)
engine.backward(tiled, grad)

for observed, native in ((actual, expected), (tiled.grad, image.grad)):
    torch.testing.assert_close(observed, native, rtol=1e-10, atol=1e-11)

native_params = dict(reference.named_parameters())
tiled_params = dict(engine.stream_module.named_parameters())
assert native_params.keys() == tiled_params.keys()
for name, param in native_params.items():
    assert param.grad is not None and tiled_params[name].grad is not None
    torch.testing.assert_close(tiled_params[name].grad, param.grad,
                               rtol=1e-10, atol=1e-11)

assert actual.shape == (1, 3, 80, 80)
assert tiled.grad[0, 0, 40, 54].item() == 13
assert tiled_params["third.weight"].grad[0, 0, 1, 1].item() == 18
```

The independent model sees the complete image. The prepared copy receives the same values and the same two unit output gradients. Disabling normalization keeps a pixel of value one equal to one. The tolerance accounts for FP64 summation order. The two integer checks below the tensor comparisons locate errors that could arise from assigning the wrong tile at the seam.

## Follow the FX calls

On one rank, [`prepare_streaming`](../modules/preparation.md) delegates to `_prepare_analytical` in `lightstream/_streaming_setup.py`. The example supplies the plan for the selected rectangle. Strict reuse checks the graph and tile before installing layers. Under `lightstream/core/analytical_geometry/`, `tracer.trace_calls` follows the Python wiring with a symbolic image. The registry treats each `nn.Conv2d` as a leaf. Here is the FX call sequence with the placeholder and return included.

```text
placeholder  image
call_module  first   (image,)
call_module  second  (first,)
call_module  third   (second,)
output       third
```

`binding.bind_calls` resolves each spatial operand to its producing call. For instance, `second` reads `first`. Its kernel is (3, 3), stride (1, 1), padding (1, 1) and dilation (1, 1). The registry supplies `ConvolutionGeometry`. No sample image is needed to find this wiring.

## Trim the interior

The [window equations](../tiling_systems.md#find-the-valid-interior) give an effective width of three. The first call has input interval `[0, 32)`. Substitution gives `m = floor((32 + 2 − 3) / 1) + 1 = 32`, `u = 1` and `v = 1 + floor((32 + 1 − 3) / 1) = 31`. The available width is `31 − 1 = 30`.

On each axis, convolution at index `j` reads `j−1` through `j+1`. Padding keeps the array width at 32. On an interior tile the zero to the left of column 0 replaces a real neighbor. After the first convolution, only `[1, 31)` is reliable. After the next, index 1 itself depends on the unreliable index 0 from the first layer. Repeat the argument on the right and on the vertical axis.

| FX value | Array per channel | Receptive width | Lost on each side | Valid rows and columns | Valid area |
| --- | --- | --- | --- | --- | --- |
| `image` | 32 × 32 | 1 | 0 | `[0, 32)` | 32 × 32 |
| `first` | 32 × 32 | 3 | 1 | `[1, 31)` | 30 × 30 |
| `second` | 32 × 32 | 5 | 2 | `[2, 30)` | 28 × 28 |
| `third` | 32 × 32 | 7 | 3 | `[3, 29)` | 26 × 26 |

**Interior tile, one row.** Each character is one position. A dot marks a query that can see artificial padding. An `o` marks a reliable query.

```text
local column  00000000001111111111222222222233
              01234567890123456789012345678901
image         oooooooooooooooooooooooooooooooo
first         .oooooooooooooooooooooooooooooo.
second        ..oooooooooooooooooooooooooooo..
third         ...oooooooooooooooooooooooooo...
```

All four grids have stride (1, 1) and doubled origin (0, 0). The horizontal and vertical calculations agree, so the valid step is 26 in each direction. With three lost positions on both sides, a tile needs at least seven input pixels per axis to leave one reliable position.

Read the two reports from the example side by side. [`analysis.explain()`](../modules/preparation.md#read-the-tile-report) gives the bound before you choose a tile. At six pixels the two three-pixel borders meet. Seven leaves one usable position. The report from `for_tile` gives the step for the selected 32 pixels, which leaves 26 usable positions. You can compare another size on the same analysis before preparing the engine.

## Read the cache and installation

The reverse walk starts at `third` with `[3, 29)`. Its three taps require `[2, 30)` on `second`. Continuing gives `[1, 31)` on `first` and `[0, 32)` on `image`. Every input position can matter even though the tile discards six output positions per axis.

`cache.encode_analytical_cache` stores four keys: `schema`, `fingerprint`, `plan` and `digest`. The plan holds data, including the ordered size instructions. Inspect the decoded fields through the live binding. This is a readable excerpt of the expected values, with one entry per spatial call.

```python
cache = engine.get_tile_cache()
assert set(cache) == {"schema", "fingerprint", "plan", "digest"}
geometry = engine.analytical_plan.geometry
assert geometry.minimum_tile_size == (7, 7)
assert geometry.required_input_alignment == (1, 1)
assert geometry.safe_step == (26, 26)
assert geometry.input_dependency[1] == (0, 0, 0, 0)
for call in geometry.calls:
    print(call.target, call.output.lost, dict(call.metadata)["dependency_loss"])
```

| Target | Forward losses (top, left, bottom, right) | Required output margins for replay | Required input margins |
| --- | --- | --- | --- |
| `first` | (1, 1, 1, 1) | (1, 1, 1, 1) | (0, 0, 0, 0) |
| `second` | (2, 2, 2, 2) | (2, 2, 2, 2) | (1, 1, 1, 1) |
| `third` | (3, 3, 3, 3) | (3, 3, 3, 3) | (2, 2, 2, 2) |

On a hit, preparation still traces the current model. `decode_analytical_cache` validates the graph and configuration, then binds the plan to current providers. To reuse this data, pass `tile_cache=cache, cache_only=True` when preparing another native copy with the same configuration. A strict mismatch fails before installation. Normal preparation regenerates stale data analytically. Use `tile_cache_path` instead of `tile_cache` for managed disk storage. Save learned weights separately.

`StreamingEngine.from_analytical` installs the resolved layers through `engine/preparation.py` under `lightstream/core/`. The installation transaction calls `StreamingConv2d.from_reference` for each convolution. Each replacement retains the original weight and bias objects. The convolution's replay stride describes its **input** grid, so each spatial stride here is one. The engine binds `grad_lost` from the call's `dependency_loss`. The single-head replay overlap is `32 − 26 = 6` in input pixels, even though the input dependency margins are all zero.

## Shift the last tile

For an 80 × 80 image, the three size rules preserve 80 on both axes. The planner needs `1 + ceil((80 − 32) / 26) = 3` starts per axis. The first two starts are 0 and 26. The next nominal origin, 52, would extend to 84. With period one, the final tile moves back four pixels to `80 − 32 = 48`.

Follow global row 40. Only the middle tile row owns it. Its local row is `40 − 26 = 14`. Across that row, these are the horizontal intervals.

| Tile | Input columns | Valid local output | Valid global output | Owned global output | Owned local output |
| --- | --- | --- | --- | --- | --- |
| A | `[0, 32)` | `[0, 29)` | `[0, 29)` | `[0, 29)` | `[0, 29)` |
| B | `[26, 58)` | `[3, 29)` | `[29, 55)` | `[29, 55)` | `[3, 29)` |
| C | `[48, 80)` | `[3, 32)` | `[51, 80)` | `[55, 80)` | `[7, 32)` |

**Shifted right edge.** A and C keep their real outer padding. The overlap of the two input slices B and C is ten pixels. After removing three invalid queries from each artificial side, four reliable copies still coincide.

```text
global column     48 49 50 51 52 53 54 55 56 57 58 59
B local index     22 23 24 25 26 27 28 29 30 31  -  -
C local index      0  1  2  3  4  5  6  7  8  9 10 11
B output           B  B  B  B  B  B  B  x  x  x  -  -
C output           x  x  x  =  =  =  =  C  C  C  C  C
stitched owner     B  B  B  B  B  B  B  C  C  C  C  C

x  artificial border     =  valid but already owned     -  outside tile
```

Apply the same slices vertically. Each cell below names its input origin `(y, x)`. The labels above and to the left give its **owned output** range. For example, the bottom-right tile owns `[55, 80) × [55, 80)`. Its local crop starts at (7, 7).

```text
                       owned columns
                [0,29)     [29,55)    [55,80)
             +----------+----------+----------+
    [0,29)   |  (0,0)   |  (0,26)  |  (0,48)  |
             +----------+----------+----------+
   [29,55)   | (26,0)   | (26,26)  | (26,48)  |  row 40
             +----------+----------+----------+
   [55,80)   | (48,0)   | (48,26)  | (48,48)  |
             +----------+----------+----------+
```

The lengths sum to `29 + 26 + 25 = 80`. The nine rectangles cover exactly `80 × 80 = 6,400` positions per channel. At (40, 54), B writes local (14, 28). At (40, 55), C writes local (14, 7). The first query uses real data through column 57 and the second through column 58.

## Add the two input gradients

For the selected channel and row, each layer sums three neighboring values. Starting at a single unit output gradient, count the paths to input offsets −3 through +3.

```text
offset from query    -3  -2  -1   0  +1  +2  +3
one layer back        0   0   1   1   1   0   0
two layers back       0   1   2   3   2   1   0
three layers back     1   3   6   7   6   3   1
```

B owns query 54. Its center contributes **7** to input 54. C owns query 55. Offset −1 contributes **6** to the same input. The correct gradient at `[0, 0, 40, 54]` is **13**. Crediting C for query 54 as well would double-count that query. Ignoring C's input halo would drop the six.

The last convolution sees a value of nine at both query centers because the first two layers turn the interior ones into threes and then nines. The center coefficient for channel zero therefore receives `9 × 1 + 9 × 1 = 18`. The full PyTorch comparison checks all the other coefficients and biases too.

## Follow the recorded traversal

The last tile begins at (48, 48) in both passes. Its right and bottom flags stay set. Replay crops the local output and the matching upstream slice to `[7, 32)` on each axis. The first owned output at local column 7 can depend on tile input columns 4 through 10, including columns 4, 5 and 6 to the left of the owned crop. Keep those dependencies until the tile's autograd computation finishes.

`ImageTilePlan` in `lightstream/core/engine/planning.py` supplies the starts. The forward pass records them in row order. `assembly.py` clips each head and uses `_new_value_indices` to copy only the newly owned rectangle. The plan and traversal stay live while the caller forms the upstream gradient.

`StreamingEngine.backward` checks the image and the gradient structure and shapes. For a terminal reducer it starts one replay of the saved statistics. Each recorded tile gets its own coordinates through the autograd call. `tiled_backward.py` uses the same ownership rule for dense outputs. The specialized convolution in `lightstream/core/layers/conv.py` computes the full local input and weight gradients. PyTorch accumulates contributions to the shared input leaf and parameters. Once replay ends, the engine releases the image and reducer state. If replay fails partway through, clear partial gradients and repeat forward before retrying.

For the symbolic controls, see `tests/geometry/test_local_controls.py` and `tests/geometry/test_window_contract.py` in the repository. The CUDA replay cases in `tests/engine/test_replay_lifecycle.py` check shifted seams and shared dependencies against full-image PyTorch. For other samplers, return to [grid spacing and backward bounds](../tiling_systems.md). See the [preparation API](../modules/preparation.md) and [PyTorch interface](../tutorials/interfaces.md) for integrating the engine into a training loop.
