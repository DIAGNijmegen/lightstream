# Tiling comparisons

Run these examples from the repository root with Lightstream and its PyTorch dependencies installed.

```bash
python -m examples.tiling.compare_analytical_cnn
python -m examples.tiling.compare_analytical_resnet --arch 18 --device cpu
python -m examples.tiling.compare_analytical_convnext --arch atto --device cpu
python -m examples.tiling.compare_analytical_nat --arch pico --attention-backend natten --strict
python -m examples.tiling.compare_analytical_segment --strict
python -m examples.tiling.compare_analytical_sshr --device cuda --legacy-cache-device cuda --strict
```

The CNN command runs a single convolution and a small CNN. The ResNet command runs through layer4. ResNet BatchNorm uses running statistics, and its affine parameters are frozen. The ConvNeXt command runs the selected backbone's stem and four stages, with frozen normalization affine parameters and layer scale initialized to one.

The NAT command runs the NCHW tokenizer, all four stages, and final channel normalization with randomly initialized weights. It defaults to NATTEN and CUDA for evaluation and legacy probing. Flex and NATTEN share one analytical rule for dilation-one shifted neighborhoods. Choose `--attention-backend flex` to compare using eager FP64 Flex; it can materialize dense attention scores, so full backbones at these tile sizes may require substantially more GPU memory. See the [NAT backend requirements](../../docs/models/nat.md#supported-dependency-and-api).

The Segment command uses a randomly initialized ResNet18 encoder through layer3 and compares the three bilinearly upsampled maps and their fused map. It freezes BatchNorm affine weights and uses running statistics. Select `--outputs reduced` to compare the four existing terminal attention pooling outputs and their combined backward pass. Add `--mask` to apply the same synthetic spatial mask across all selected paths. The multi-output tile report lists each spatial head's forward bound and which head limits the shared step.

The SSHR command compares four native-resolution branches at strides 4, 8, 16, and 32, plus the input-resolution fused map. Use `--outputs reduced` for the five terminal means and add `--mask` to test mask resizing at each output stride. It uses a randomly initialized ResNet18 with frozen BatchNorm affine parameters. The example initializes the rectification and context scales to `0.125` to exercise both branches during parity checks.

## CLI reference

| Option | Available in | Default | Behavior |
|---|---|---|---|
| `-h`, `--help` | All | Off | Show the command's options and exit. |
| `--arch {18,34,50}` | ResNet | `18` | Select the backbone. |
| `--arch VARIANT` | ConvNeXt | `atto` | Select the backbone. Use `--help` for the variants available in your installed timm. |
| `--arch {pico,nano,mini,tiny,small,base}` | NAT | `pico` | Select the NCHW NAT backbone. |
| `--attention-backend {natten,flex,auto}` | NAT | `natten` | Select the neighborhood attention backend. Auto prefers compatible NATTEN and otherwise selects Flex. |
| `--device {cpu,cuda}` | ResNet, ConvNeXt, NAT, Segment, SSHR | `cpu`, or `cuda` for NAT | Select the forward and backward evaluation device. CUDA requires an available device. The CNN command evaluates on CPU. |
| `--outputs {maps,reduced}` | Segment, SSHR | `maps` | Compare the spatial maps or the terminal pooled predictions. |
| `--mask` | Segment, SSHR | Off | Apply a synthetic spatial mask in reduced mode. |
| `--tile-size PIXELS` | All | [By example](#default-dimensions) | Set the side length of each square input tile. |
| `--image-height PIXELS`, `--image-width PIXELS` | All | [By example](#default-dimensions) | Set the two input dimensions independently. Both must be at least the tile size, and at least one must be larger. |
| `--compare PAIR` | All | [All three pairs](#select-a-comparison) | Select a comparison. Repeat to select more than one. |
| `--atol VALUE` | All | `1e-11` | Set the absolute part of the per-element tolerance. Both tolerances must be finite and nonnegative. |
| `--rtol VALUE` | All | `1e-10` | Set the relative part of the per-element tolerance. |
| `--strict` | All | Off | Exit nonzero when a selected comparison exceeds tolerance. In report mode, numerical failures are reported and structural errors still fail. |
| `--verbose` | All | Off | Include per-layer cache fields, full tile origins, and up to ten ranked parameter errors plus the worst tolerance violation if needed. |
| `--legacy-cache-device {cpu,cuda}` | All | `cpu`, or `cuda` for NAT | Select the legacy probe device independently of evaluation. Applies when a legacy comparison is selected. Analytical geometry stays on CPU. |
| `--legacy-cache-progress`, `--no-legacy-cache-progress` | All | On when legacy is selected | Show or hide the legacy constructor's cache preparation and probe messages. Use `python -u` if output is buffered. |
| `--per-layer` | All | Off | Include per-layer cache fields and every named parameter gradient comparison. Combine with `--verbose` to see full tile origins. |
| `--repeat-legacy` | All | Off | Run legacy a second time with the same weights, input, and upstream gradient. Requires a selected comparison involving legacy. Numerical differences in the repeat are diagnostic even in strict mode. |
| `--diagnose-cuda` | ResNet | Off | Enable the legacy repeat when `--device cuda` is selected. |
| `--trace-weight [auto\|LAYER:OUT,IN,ROW,COL]` | ResNet, ConvNeXt, NAT | Off | Trace a convolution coefficient. Bare `--trace-weight` selects `auto`. An explicit selector uses zero-based indices. Both forms require a selected comparison involving untiled. |

### Default dimensions

| Example | Default tile size | Default image height × width | Size rules |
|---|---:|---:|---|
| CNN | 128 | 368 × 368 | Tile size must be even and at least 32. Both image dimensions must be even. |
| ResNet | 2560 | 3200 × 3200 | Tile size must be positive. Tile and image dimensions must be multiples of 32. |
| ConvNeXt | 3200 | 3200 × 3328 | Tile size must be positive. Tile and image dimensions must be multiples of 32. |
| NAT | 2560 | 3072 × 3104 | Tile size must be positive. Tile and image dimensions must be multiples of 32. Larger variants may need larger tiles. |
| Segment | 768 | 1440 × 1520 | Tile size must be positive. Tile and image dimensions must be multiples of 16. |
| SSHR | 3072 | 4608 × 4608 | Tile size must be positive. Tile and image dimensions must be multiples of 256 for the ResNet18 rectification path. |

## Select a comparison

| `--compare` value | Executions needed |
|---|---|
| `analytical-vs-untiled` | Analytical tiling and untiled PyTorch |
| `legacy-vs-untiled` | Legacy tiling and untiled PyTorch |
| `analytical-vs-legacy` | Both tiled paths |

With no `--compare` options, all three comparisons run. Repeat the flag to select multiple comparisons. Each execution is shared by the comparisons that need it. The model weights, image, and upstream gradient are shared across the selected paths.

When analytical tiling is selected, cache setup always reports the smallest aligned square tile that the FX graph supports. It shows the forward bound at that minimum and, when there is a smaller aligned candidate, the first FX node and calculation that rule that candidate out. If the requested tile is invalid, setup stops and reports the failing node for that size too. The minimum uses geometry only and may leave a very small tile step.

The core cache API prints the report by default for square tiles.

```python
from lightstream.core.analytical_geometry import graph_cache, trace_geometry

cache = graph_cache(trace_geometry(model), tile_size, tile_size)
```

Pass a callable as `report` to send each line elsewhere, such as to a logger. With reporting enabled, `InvalidTileError` includes the minimum size and the geometry failure for the requested tile. Pass `report=None` to skip the minimum-size search and build the requested cache directly. Rectangular tiles build directly.

The forward bound for each axis is `(output tile extent − leading loss − trailing loss) × output stride`. The two losses count discarded positions on opposite sides in the output feature grid. Multiplying the usable extent by the output stride converts the bound to input pixels.

```bash
python -m examples.tiling.compare_analytical_cnn --compare analytical-vs-untiled
python -m examples.tiling.compare_analytical_resnet --arch 34 --device cuda --compare analytical-vs-legacy --verbose
python -m examples.tiling.compare_analytical_cnn --strict --atol 1e-11 --rtol 1e-10
python -m examples.tiling.compare_analytical_resnet --arch 34 --device cuda --trace-weight --repeat-legacy
```

## Read the result

- **Cache geometry** shows the aggregate `Lost` fields and alignment. Differences here are diagnostic.
- **Tile plans** shows actual steps in input pixels, grid shapes, tile counts, and backward replay counts. It prints the cache values and their sources alongside the arithmetic for each axis. Legacy `tile_gradient_lost` comes from the cumulative backward probe on the input tile. Analytical `tile_gradient_lost` is derived from the forward valid output span converted to input pixels. Its trailing margins are the input tile size minus that span, clamped to zero. The separately reported `analytical_input_dependency_lost` describes the reverse FX dependency envelope. The planner also applies per-layer backward constraints and alignment.
- **FP64 parity** reports forward output, input gradient, and trainable parameter gradients. Each value is allowed an absolute error of `atol + rtol * abs(reference)`. The reference is the second mode in the comparison. The defaults are `atol=1e-11` and `rtol=1e-10`. For two tiled paths, the report also checks whether the ordered tile origins, boundary flags, and output replay windows match.
- **Final summary** gives a verdict for each pair and quantity. `exact` means every compared value agrees exactly. `within tolerance` means some values differ but all are within the allowance. `outside tolerance` means one or more exceeded it. Shape or dtype mismatches, missing required gradients, and nonfinite values always fail the command. Numerical differences outside tolerance fail the selected checks with `--strict`.

The `max error/allowance` is the highest ratio of absolute error to the allowed error at the same element. A value of `0.00131371` uses about `0.131%` of the tolerance. Values above `1` exceed the tolerance.

Use `--per-layer` to see the cache fields for each layer and all named parameter gradient errors for every selected comparison. When both caches run, differing layer fields are marked `DIFFERENT`. Combine it with `--verbose` if you also want the full tile origins.

`--repeat-legacy` adds a reproducibility check with the same weights, image, and upstream gradient. Select a comparison involving legacy to use it. ResNet also accepts `--diagnose-cuda` with `--device cuda`. The repeat's numerical verdict is diagnostic.

On ResNet and ConvNeXt, use `--trace-weight LAYER:OUT,IN,ROW,COL` to trace a coefficient from a named convolution. Select a comparison involving untiled as the spatial reference.

```bash
python -m examples.tiling.compare_analytical_resnet --arch 18 --trace-weight 4.0.conv1:0,0,1,1
python -m examples.tiling.compare_analytical_convnext --compare analytical-vs-untiled --trace-weight 1.0.blocks.0.conv_dw:5,0,3,3
```

Find module paths with `model.named_modules()`. The input index is relative to the convolution's group, so a depthwise weight always has input index zero. The report compares contributions near and away from tile edges and compares their sum with the recorded gradient.

Use bare `--trace-weight` or `--trace-weight auto` to skip looking up the layer and indices. The runner picks the traceable weight coefficient with the highest error divided by its tolerance allowance across the selected comparisons. It then reruns untiled and the tiled paths involved in that comparison using the original input, upstream gradient, and caches. If every traceable weight is within tolerance, the runner skips the trace.

```bash
python -m examples.tiling.compare_analytical_resnet --arch 50 --compare analytical-vs-untiled --trace-weight auto
```

## Add a model example

`_comparison.py` provides the Python interface for examples in this folder. Supply a model with a tensor or nested tensor outputs and an FP64 NCHW image on the evaluation device. Configure frozen parameters before calling. The runner makes its own FP64 eval copies, samples one upstream per output, and reuses the full gradient structure across comparisons. Pass `mask` for a model whose terminal reducers accept a shared spatial mask.

```python
import torch
from torch import nn

from examples.tiling._comparison import run_comparisons

torch.manual_seed(42)
model = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1))
image = torch.randn(1, 3, 192, 192, dtype=torch.float64)

ok = run_comparisons(
    "Single convolution",
    model,
    image,
    tile_size=128,
    comparisons=("analytical-vs-untiled",),
    strict=True,
)
if not ok:
    raise SystemExit(1)
```

Use `add_comparison_arguments` and `comparison_options` to reuse the CLI switches in a new entry point. The runner reports directly to the terminal and returns the exit verdict. By default it samples a standard normal upstream tensor using a local seed of `43`. You can pass `make_upstream(output)` to compute a different upstream tensor once, for example from a task loss. When computing a loss derivative, call `requires_grad_()` on a detached copy of the output inside that callback.

Pass `legacy_cache_device="cuda"` to run the legacy probes on CUDA. The evaluation device still comes from the input image. Cache RSS measurements show host memory.

For an optional coefficient trace, pass a `WeightProbe` from `_probes.py` with the module path and OIHW weight index. The layer must run once per tile and preserve its spatial grid. The probe handles stride-one convolutions, including grouped and depthwise convolutions, with numeric zero padding and a batch of one. The analytical bilinear rule supports fixed integer scales with `align_corners=False` on an integer output lattice. It requires the input tile and image to preserve the coarse-grid alignment at snapped edges. These helpers are internal to the examples.

See the [tiling systems tutorial](../../docs/tiling_systems.md) for what the cache fields mean and how tile replay reconstructs gradients.
