# Tiling comparisons

Run these examples from the repository root with Lightstream and the required model dependencies installed. Select CUDA for the owner checks below; compatible non-attention examples also accept CPU. Each command defaults to FP64 analytical tiling with an independent, untiled PyTorch reference. Start with the small CNN. Use `--strict` to return a failing exit status on numerical mismatches.

```bash
python -m examples.tiling.compare_analytical_cnn --strict
python -m examples.tiling.compare_analytical_resnet --arch 18 --device cuda
python -m examples.tiling.compare_analytical_convnext --arch atto --device cuda
python -m examples.tiling.compare_analytical_segment --strict
python -m examples.tiling.compare_analytical_sshr --device cuda --strict
```

The CNN command runs a single convolution and a small CNN. The ResNet command runs through layer4. ResNet BatchNorm uses running statistics, and its affine parameters are frozen. The ConvNeXt command runs the selected backbone's stem and four stages, with trainable channel normalization and layer scale initialized to one.

To choose a size before the comparison, use [`analyze_geometry`](../../docs/modules/preparation.md#find-a-tile-before-preparing-the-engine) on the same model in the same mode. The CLI takes one side length for a square tile. Start with the larger minimum dimension and round it up to a common multiple of both entries in `tile_multiple`. Check the example's [dimension requirements](#default-dimensions) as well. Pass `--verbose` to see which head limits the step for your choice.

For a small shifted-edge check use the default CNN dimensions with `--strict --verbose`. The first convolution uses a 126-pixel step. The report shows snapped boundary origins and valid windows before overlap ownership is assigned. Expect both final summaries to include forward, input gradient and parameter gradient results.

The NAT command runs the NCHW tokenizer, all four stages, and final channel normalization with randomly initialized weights. The default backend is NATTEN. Its CUDA verification is deferred. Flex and NATTEN share one analytical rule for dilation-one shifted neighborhoods. Choose `--attention-backend flex --dtype float64` to request eager FP64 Flex; it can materialize dense attention scores, so full backbones at these tile sizes may require substantially more GPU memory. See the [NAT backend requirements](../../docs/models/nat.md#supported-dependency-and-api).

The Segment command uses a randomly initialized ResNet18 encoder through layer3 and compares the three bilinearly upsampled maps and their fused map. It freezes BatchNorm affine weights and uses running statistics. Select `--outputs reduced` to compare the four existing terminal attention pooling outputs and their combined backward pass. Add `--mask` to apply the same synthetic spatial mask across all selected paths. The multi-output tile report lists each spatial head's forward bound and which head limits the shared step.

The SSHR command compares four native-resolution branches at strides 4, 8, 16, and 32, plus the input-resolution fused map. Use `--outputs reduced` for the five terminal means and add `--mask` to test mask resizing at each output stride. It uses a randomly initialized ResNet18 with frozen BatchNorm affine parameters. The reduced comparison explicitly selects FP64 accumulation. The example initializes the rectification and context scales to `0.125` to exercise both branches during parity checks.

## CLI reference

| Option | Available in | Default | Behavior |
|---|---|---|---|
| `-h`, `--help` | All | Off | Show the command's options and exit. |
| `--arch {18,34,50}` | ResNet | `18` | Select the backbone. |
| `--arch VARIANT` | ConvNeXt | `atto` | Select the backbone. The chosen variant must be available in the installed timm. |
| `--arch {pico,nano,mini,tiny,small,base}` | NAT | `pico` | Select the NCHW NAT backbone. |
| `--attention-backend {natten,flex,auto}` | NAT | `natten` | Select the neighborhood attention backend. Auto prefers compatible NATTEN and otherwise selects Flex. |
| `--dtype {float32,float64}` | NAT | `float64` | Select comparison precision explicitly; backend support is unverified. |
| `--device {auto,cpu,cuda}` | All | `auto` | Auto chooses CUDA when available and otherwise CPU. NAT requires CUDA and rejects CPU fallback. |
| `--outputs {maps,reduced}` | Segment, SSHR | `maps` | Compare the spatial maps or the terminal pooled predictions. |
| `--mask` | Segment, SSHR | Off | Apply a synthetic spatial mask in reduced mode. |
| `--tile-size PIXELS` | All | [By example](#default-dimensions) | Set the side length of each square input tile. |
| `--image-height PIXELS`, `--image-width PIXELS` | All | [By example](#default-dimensions) | Set the two input dimensions independently. Both must be at least the tile size, and at least one must be larger. |
| `--compare PAIR` | All | `analytical-vs-untiled` | Compare tiled outputs and gradients against native PyTorch. |
| `--atol VALUE` | All | `1e-11` | Set the absolute part of the per-element tolerance. Both tolerances must be finite and nonnegative. |
| `--rtol VALUE` | All | `1e-10` | Set the relative part of the per-element tolerance. |
| `--strict` | All | Off | Exit nonzero when a selected comparison exceeds tolerance. In report mode, numerical failures are reported and structural errors still fail. |
| `--verbose` | All | Off | Include per-layer geometry, full tile origins, and up to ten ranked parameter errors plus the worst tolerance violation if needed. |
| `--per-layer` | All | Off | Include per-layer geometry and every named parameter gradient comparison. Combine with `--verbose` to see full tile origins. |
| `--trace-weight [auto\|LAYER:OUT,IN,ROW,COL]` | ResNet, ConvNeXt, NAT | Off | Trace a convolution coefficient. Bare `--trace-weight` selects `auto`. An explicit selector uses zero-based indices. |

### Default dimensions

| Example | Default tile size | Default image height × width | Size rules |
|---|---:|---:|---|
| CNN | 128 | 368 × 368 | Tile size must be even and at least 32. Both image dimensions must be even. |
| ResNet | 2560 | 3200 × 3200 | Tile size must be positive. Tile and image dimensions must be multiples of 32. |
| ConvNeXt | 3200 | 3200 × 3328 | Tile size must be positive. Tile and image dimensions must be multiples of 32. |
| NAT | 2560 | 4800 × 4800 | Tile size must be positive. Tile and image dimensions must be multiples of 32. Larger variants may need larger tiles. |
| Segment | 768 | 1440 × 1520 | Tile size must be positive. Tile and image dimensions must be multiples of 16. |
| SSHR | 3072 | 4608 × 4608 | Tile size must be positive. Tile and image dimensions must be multiples of 256 for the ResNet18 rectification path. |

## Select a comparison

The only pair is `analytical-vs-untiled`. The runner prepares a separate model copy with `lightstream.prepare_streaming` and runs the unconverted PyTorch copy on the full image. Both receive identical parameters, input values, masks and upstream gradients. Repeating the supported pair selects it once.

For historical measurements use a separate checkout of the old revision from before [T23](https://github.com/DIAGNijmegen/lightstream/pull/465) at [`0d461e2`](https://github.com/DIAGNijmegen/lightstream/tree/0d461e21d1cd5435c504278628b3470d07e88589). That revision owns `legacy-vs-untiled`, `analytical-vs-legacy`, the legacy cache switches, `--repeat-legacy` and `--diagnose-cuda`. The current commands reject these options before loading model dependencies.

The forward bound for each axis is `(output tile extent − leading loss − trailing loss) × output stride`. The two losses count discarded positions on opposite sides in the output feature grid. Multiplying the usable extent by the output stride converts the bound to input pixels.

```bash
python -m examples.tiling.compare_analytical_cnn --compare analytical-vs-untiled
python -m examples.tiling.compare_analytical_resnet --arch 34 --device cuda --verbose
python -m examples.tiling.compare_analytical_cnn --strict --atol 1e-11 --rtol 1e-10
python -m examples.tiling.compare_analytical_resnet --arch 34 --device cuda --trace-weight
```

## Read the result

- **Analytical geometry** reports the minimum tile, alignment, and safe step in input pixels. Layer borders count positions on each layer’s own grid. With `--verbose`, read the limiting output and call for height and width, the preceding aligned size on each axis, and the interior crop in top, left, bottom, right order. The report uses the installed plan.
- **Tile plans** reports the actual step in input pixels, grid shapes, tile counts, and backward replay. Each axis uses the smallest forward bound across heads rounded down to the shared alignment.
- **Parity** reports forward output, input gradient, and trainable parameter gradients. Each value is allowed an absolute error of `atol + rtol * abs(reference)`. The reference is the second mode in the comparison. The defaults are `atol=1e-11` and `rtol=1e-10`.
- **Final summary** gives a verdict for each pair and quantity. `exact` means every compared value agrees exactly. `within tolerance` means some values differ but all are within the allowance. `outside tolerance` means one or more exceeded it. Shape or dtype mismatches, missing required gradients, and nonfinite values always fail the command. Numerical differences outside tolerance fail the selected checks with `--strict`.

The `max error/allowance` is the highest ratio of absolute error to the allowed error at the same element. A value of `0.00131371` uses about `0.131%` of the tolerance. Values above `1` exceed the tolerance.

Use `--per-layer` for the geometry of each call and every named parameter gradient. Combine it with `--verbose` for the full tile origins.

On ResNet and ConvNeXt, use `--trace-weight LAYER:OUT,IN,ROW,COL` to trace a coefficient from a named convolution. Untiled execution provides the spatial reference.

```bash
python -m examples.tiling.compare_analytical_resnet --arch 18 --trace-weight 4.0.conv1:0,0,1,1
python -m examples.tiling.compare_analytical_convnext --compare analytical-vs-untiled --trace-weight 1.0.blocks.0.conv_dw:5,0,3,3
```

Find module paths with `model.named_modules()`. The input index is relative to the convolution's group, so a depthwise weight always has input index zero. The report compares contributions near and away from tile edges and compares their sum with the recorded gradient.

Use bare `--trace-weight` or `--trace-weight auto` to skip looking up the layer and indices. The runner picks the traceable weight coefficient with the highest error divided by its tolerance allowance against the untiled reference. It then reruns untiled and the tiled paths involved in that comparison using the original input, upstream gradient, and analytical plan. If every traceable weight is within tolerance, the runner skips the trace.

```bash
python -m examples.tiling.compare_analytical_resnet --arch 50 --compare analytical-vs-untiled --trace-weight auto
```

## Add a model example

`_comparison.py` provides the Python interface for examples in this folder. Supply a model with a tensor or nested tensor outputs and an FP32 or FP64 RGB NCHW image on the chosen device. Configure frozen parameters before calling. The runner makes its own eval copies in the input dtype, samples one upstream per output, and reuses the full gradient structure across both paths. Pass `mask` for a model whose terminal reducers accept a shared spatial mask.

```python
import torch
from torch import nn

from examples.tiling._comparison import run_comparisons

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

torch.manual_seed(42)
model = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1))
image = torch.randn(1, 3, 192, 192, dtype=torch.float64, device="cuda")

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

Import `add_comparison_arguments`, `comparison_options`, and `resolve_device` from `_options.py`. Parse the switches and call `resolve_device(parser, args)` before loading the model factory. The runner reports directly to the terminal and returns the exit verdict. By default it samples a standard normal upstream tensor using a local seed of `43`. You can pass `make_upstream(output)` to compute a different upstream tensor once, for example from a task loss. When computing a loss derivative, call `requires_grad_()` on a detached copy of the output inside that callback.

For an optional coefficient trace, pass a `WeightProbe` from `_probes.py` with the module path and OIHW weight index. The layer must run once per tile and preserve its spatial grid. The probe handles stride-one convolutions, including grouped and depthwise convolutions, with numeric zero padding and a batch of one. The analytical bilinear rule supports fixed integer scales with `align_corners=False` on an integer output lattice. It requires the input tile and image to preserve the coarse-grid alignment at snapped edges. These helpers are internal to the examples.

See the [tiling systems tutorial](../../docs/tiling_systems.md) for how analytical geometry determines tile placement and how tile replay reconstructs gradients.

## Owner command matrix

These manual comparisons are not pytest or CI jobs. Install Lightstream with PyTorch,
torchvision and timm first; the NAT commands additionally need a compatible CUDA
attention backend. Choose tile sizes large enough for each model's analytical
minimum and available device memory. The following retain the existing tolerances (also for the optional NAT FP32 route);
a discrepancy is a finding for Stephan, not an automatic acceptance.

~~~bash
# Near-tile shifted edge, irregular rectangle, double and larger; two tile sizes.
python -m examples.tiling.compare_analytical_cnn --device cuda --tile-size 128 --image-height 130 --image-width 142 --strict --verbose
python -m examples.tiling.compare_analytical_cnn --device cuda --tile-size 128 --image-height 256 --image-width 320 --strict --verbose
python -m examples.tiling.compare_analytical_cnn --device cuda --tile-size 96 --image-height 194 --image-width 250 --strict --verbose

# All shipped tiling families, with dense, reduced and masked heads.
python -m examples.tiling.compare_analytical_resnet --device cuda --strict --trace-weight auto
python -m examples.tiling.compare_analytical_convnext --device cuda --strict --trace-weight auto
python -m examples.tiling.compare_analytical_segment --device cuda --outputs maps --strict
python -m examples.tiling.compare_analytical_segment --device cuda --outputs reduced --mask --strict
python -m examples.tiling.compare_analytical_sshr --device cuda --outputs maps --strict
python -m examples.tiling.compare_analytical_sshr --device cuda --outputs reduced --mask --strict
python -m examples.tiling.compare_analytical_nat --device cuda --dtype float64 --attention-backend natten --strict

# Independent output, input-gradient and named-parameter diagnostics.
python examples/compare_grad_testnet.py --device cuda --dtype float64 --verbose
python examples/compare_grad_resnet.py --device cuda --dtype float64 --verbose
python examples/compare_grad_convnext.py --device cuda --dtype float64 --no-pretrained --verbose
python examples/compare_grad_segment.py --device cuda --dtype float64 --verbose
python examples/compare_grad_sshr.py --device cuda --dtype float64 --diagnose-saliency-assembly --verbose
python examples/compare_grad_gem.py --device cuda --dtype float64 --verbose
python examples/compare_grad_natformer.py --device cuda --dtype float32 --variant nat_pico --weights random --attention-backend natten --verbose
~~~

The shared gradient examples and GeM report **REVIEW** for finite output,
input and named parameter differences: these reports have no numerical pass
threshold. They list excluded frozen, filtered or explicitly disconnected
parameters. `--no-input-grad` skips input gradients. Missing required gradients,
shape or dtype mismatches and nonfinite values report **FAIL** and exit nonzero.
The saliency assembly option retains its existing coverage and tolerance checks;
a failure exits nonzero. `--input-grad-rtol` and `--input-grad-atol` configure
saliency diagnostics, not the general output or parameter reports. Report
discrepancies to Stephan with their context.

NAT applies its configured forward, image-gradient, parameter-gradient and SGD
update tolerances and exits nonzero on failure. `--no-input-grad` skips that
comparison. PASS covers only selected comparisons; the optional NHWC feature-map
comparison excludes its classification head. Keep all five unresolved NATTEN
failures visible until owner evidence resolves them. Use CUDA FP64 where supported
and repeat with multiple valid tile sizes and near-tile, irregular, shifted-seam
and at least double-tile images, subject to memory and backend limits. These
manual examples do not replace the strict FP64 matrix in
[the test guide](../../tests/README.md#fp64-verification). FP64 Flex and NATTEN
routes are unverified here. The NAT FP32 route keeps its existing tolerances.

The Linux-only memory example below reads /proc/self/status and resets the
process peak-RSS counter via /proc/self/clear_refs; it analyzes a randomly
initialized ResNet18 without running a model. RSS figures are platform-dependent.

~~~bash
bash examples/tiling/memory_resnet18.sh
~~~

For Camelyon install Lightning, pandas, pyvips and native libvips and provide
the licensed slide TIFFs matching examples/reference.csv; no images are shipped. The CSV supplies labels and the train/test split, not image pixels: tumor_001.tif is a positive training slide and test_001.tif is a positive test slide. Every listed TIFF must exist in the image directory for a full run.

~~~bash
python examples/camelyon.py --image-dir /path/to/packed-slides --label-csv examples/reference.csv --device cuda
~~~

Camelyon selects page 4 from each TIFF, needs sufficient memory for the chosen
tile, and its default pretrained ResNet weights must already be cached or
downloadable. It is a training workflow, not a parity check.
The NAT gradient command evaluates outputs, active input gradients, named gradients and SGD updates against its configured tolerances. The SSHR assembly check applies its own support and value thresholds. The shared gradient reporter prints absolute differences for Stephan to judge. Missing or nonfinite required gradients and failed assembly checks exit unsuccessfully. TestNet attention-gate parameters are intentionally disconnected by stopgrad_attention; WSS and SSHR retain unused classifier parameters for checkpoint compatibility. These are identified separately from one-sided missing gradients.

## Preparation paths audited for E12

The commands below are manual owner checks, not CI or pytest workloads. They
are statically traced here; their runtime results remain unverified. Factory
preparation starts with random weights for the listed comparisons. It does not
supply pretrained BatchNorm statistics. Use checkpoints with suitable statistics
for actual inference or training. Dimensions and backend support can require
substantial device memory; a command that cannot run is an unverified check.

| Entry point | Preparation path | Owner command |
|---|---|---|
| Tiling CNN | Native CNN → direct `prepare_streaming` | `python -m examples.tiling.compare_analytical_cnn --device cuda --strict` |
| Tiling ResNet | Native split ResNet18 → direct preparation | `python -m examples.tiling.compare_analytical_resnet --arch 18 --device cuda --strict` |
| Tiling ConvNeXt | Native timm ConvNeXt atto → direct preparation | `python -m examples.tiling.compare_analytical_convnext --arch atto --device cuda --strict` |
| Tiling NAT | Native NCHW NAT pico → direct preparation; NATTEN requires CUDA | `python -m examples.tiling.compare_analytical_nat --arch pico --device cuda --attention-backend natten --dtype float64 --strict` |
| Tiling WSS | Native WSS spatial or reduced model → direct preparation | `python -m examples.tiling.compare_analytical_segment --device cuda --outputs reduced --mask --strict` |
| Tiling SSHR | Native SSHR spatial or reduced model → direct preparation | `python -m examples.tiling.compare_analytical_sshr --device cuda --outputs reduced --mask --strict` |
| Gradient TestNet | `streaming_testnet` factory | `python examples/compare_grad_testnet.py --device cuda --dtype float64 --verbose` |
| Gradient ResNet | `streaming_resnet50` factory, random weights | `python examples/compare_grad_resnet.py --device cuda --dtype float64 --verbose` |
| Gradient ConvNeXt | `streaming_convnext_atto` factory; switch prevents a download | `python examples/compare_grad_convnext.py --device cuda --dtype float64 --no-pretrained --verbose` |
| Gradient WSS | `streaming_wss` factory, random weights | `python examples/compare_grad_segment.py --device cuda --dtype float64 --verbose` |
| Gradient SSHR | `streaming_sshr` factory, random weights | `python examples/compare_grad_sshr.py --device cuda --dtype float64 --diagnose-saliency-assembly --verbose` |
| Gradient GeM | Native tiny model → direct preparation | `python examples/compare_grad_gem.py --device cuda --dtype float64 --verbose` |
| Gradient NAT | `streaming_nat_pico` factory and independent native reference; NATTEN requires CUDA | `python examples/compare_grad_natformer.py --device cuda --dtype float32 --variant nat_pico --weights random --attention-backend natten --verbose` |
| Memory ResNet18 | Native split ResNet18 → `analyze_geometry`, no engine installation | `bash examples/tiling/memory_resnet18.sh` |
| Camelyon | Lightning engine factory → `streaming_resnet18`; pretrained weights | `python examples/camelyon.py --image-dir /path/to/packed-slides --label-csv examples/reference.csv --device cuda` |

The memory command requires Linux `/proc` and does not check factory or engine
installation. Camelyon requires the slide TIFFs, libvips/pyvips, Lightning,
pandas, and cached or downloadable torchvision weights as described above; it
is a separate training workflow. The tiling commands do not cover the public
factories; the gradient commands do not cover every tiling family or geometry.
TestNet segmentation has no dedicated command in this matrix. Full example
results, including NATTEN and the larger image/tile combinations, remain
Stephan's manual checks. `auto` and `cpu` remain available for compatible
non-attention examples; neighborhood attention cannot fall back to CPU.
