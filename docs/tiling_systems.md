# How Lightstream plans tiles

Lightstream runs a model over overlapping pieces of an image. The result should agree with running the same model on the full image, including the gradients used to train it. A **tile cache** stores tensor sizes, sampling strides, and border widths. The engine combines that geometry with the actual image size to choose tile origins and stitch outputs. During training, it replays the tiles to compute gradients.

This tutorial compares two ways to build that cache. The **legacy cache** measures a synthetic tile by running the model forward and backward. The **analytical cache** uses a PyTorch FX graph and rules for the operators in that graph. Both are used with the same streaming engine in the example. The comparison reports their geometry side by side and checks each engine against untiled PyTorch.

## 1. Learn the grids and borders

Suppose a convolution has kernel size 3, stride 1, and padding 1. At the left edge of an interior tile, the first output sees a padding zero where the untiled convolution would see a real pixel from just outside the tile. The engine needs another tile to supply that output. At the true left edge of the image, the padding zero is part of the untiled computation and the output can be kept.

The same principle applies at intermediate feature maps. An output can depend on a feature that was already altered by an artificial tile boundary. A forward geometry rule therefore propagates validity through the graph, accounting for kernel size, stride, dilation, and padding at each operator.

| Term | Meaning |
|---|---|
| **Tile size** | The height and width of the chunk passed through the model, in image pixels. |
| **Tile step** | The nominal distance between tile origins, in image pixels. The planner can shift the final tile to the image edge. |
| **Operator stride** | The spacing between consecutive samples of an operator, in pixels of its input tensor. |
| **Head stride** | The spacing between neighboring outputs of a prediction head, measured in image pixels. A head is one model output or the spatial domain feeding a streaming reduction. |
| **Alignment** | The grid tile origins must respect to sample at the same positions as the untiled model. For example, a stride-2 convolution samples a different phase when shifted by one pixel. |
| **Halo** | The overlapping context that a tile needs to compute its retained outputs correctly. |
| **Ownership** | The choice of which tile supplies the backward contribution for a global output position. Distinct owned outputs can contribute to the same input pixel. |
| **`Lost`** | Four border widths in the order `(top, left, bottom, right)`. A width is measured in the grid associated with the field. Read the field's definition before interpreting the number as a crop. |

For example, `Lost(2, 2, 2, 2)` on a `64×64` output leaves a `60×60` interior. With head stride 2, that interior represents a span of `120×120` in the input grid. It would be a unit error to subtract those same four widths directly from the input tile size.

## 2. Work through a backward probe by hand

Start with the familiar chain rule. If one layer computes `y = f(x)), its backward pass receives the gradient `g_y = ∂L/∂y` from the layers after it. It multiplies that vector by the transpose of the layer's Jacobian to obtain `g_x = J_fᵀ g_y`. The two vectors live on different sides of the layer. With a stride-2 convolution, they even have different spatial sizes.

**Backward probing** runs that same calculation during cache setup with a deliberately chosen gradient vector. There is no training loss in this measurement. The engine wants to learn how a synthetic signal spreads through the tile given the model's operator geometry. A separate backward pass during training uses the actual upstream gradient and the real model weights.

A **validity mask** is a grid of true/false values. Each value answers a particular question about one spatial position. A forward validity mask asks whether a tile output agrees with the full-image output under the operator's boundary rules. The legacy backward validity mask asks whether a position meets the synthetic probe's near-maximum criterion. A mask can describe individual positions. A `Lost` value summarizes its outer border by recording the rectangle's margins, so it has no representation for holes inside that rectangle.

### An eight-position example

Take a one-dimensional tile with eight inputs, indexed from 0 to 7, and use the convolution `y[j] = x[j−1] + x[j] + x[j+1]`. It has stride 1 and zero padding 1. Assume this tile is in the image interior. Outputs 0 and 7 touch artificial padding, so the forward-valid outputs are 1 through 6. The legacy probe puts a 1 on each valid output and 0 on the rest.

For these unit weights the chain rule gives `g_x[i] = g_y[i−1] + g_y[i] + g_y[i+1]`, using zero for an out-of-range index. Apply it to the probe seed and read the rows from top to bottom.

~~~text
Position                              0  1  2  3  4  5  6  7
Forward-valid outputs / probe seed    0  1  1  1  1  1  1  0
Input response from the chain rule    1  2  3  3  3  3  2  1
Legacy near-maximum input mask        0  0  1  1  1  1  0  0
Analytical input dependency region    1  1  1  1  1  1  1  1
~~~

The incoming output seed has a one-position border on each end. That is this layer's **`grad_lost`** along the axis. On the input side, the two modes record **`backward_valid_lost`** differently:

- **Legacy reads the fourth row.** The maximum response is 3. Positions 2 through 5 reach it, so there are two lost positions on each end. Input 1 still receives a contribution of 2. It fails the probe criterion because an output outside this tile's retained region would supply the remaining contribution.
- **Analytical reads the fifth row.** Every input participates in at least one of the retained output windows. The dependency envelope reaches both ends, so its lost width is zero on both sides. The FX implementation derives the same envelope directly from the window coordinates, without constructing or backpropagating the probe tensor.

If another convolution precedes this one, it receives the result on the current layer's input grid, which is also the preceding layer's output grid in a simple chain. For the legacy convolutions in this tutorial, the hook actually substitutes a synthetic gradient with `9` at accepted positions and `−1` elsewhere before continuing backward. This carries the mask into the next probe calculation. The analytical walk carries the bounds of the dependency envelope. That is why the legacy margins can compound while the analytical envelope can spread toward the edges.

## 3. Follow the two cache generators

### Legacy measurement

1. Prepare a synthetic input tile and temporarily give convolutions positive, constant weights. The forward probe uses spatial responses and operator-specific rules to infer border widths. The setup restores the model weights for normal execution.
2. Seed the backward probe with ones in the retained output region and zeros in its border. For the convolutions in this tutorial, a backward hook measures the region where the synthetic input gradient is near its maximum. The stride-2 convolution also triggers an overlap trim because the effective kernel size exceeds its stride.
3. Pass the resulting synthetic validity mask toward the input. Each layer starts from the validity information propagated by later layers, so the recorded borders are cumulative. The final input border becomes `tile_gradient_lost`.

The probe measures a property of the synthetic response. An input close to a seam may receive only some of its gradient contributions from the current tile and have a smaller probe value. The legacy validity mask can exclude that position even though the tile's partial contribution is valid and useful.

### Analytical geometry

1. Trace the model with FX. Apply geometry rules to compute tensor shapes, sampling grids, and forward-valid regions. For a convolution, an output window can be retained when all of its required samples are valid under the full-image boundary rules.
2. Start from the retained output rectangle and walk back through the convolution chain. Project it onto each convolution's input grid using kernel size, stride, dilation, and padding. Keep the bounding interval of positions those outputs can reach, clipped to the input tensor. With dilation or stride, a bounding interval can include positions between actual samples.
3. Store the resulting input dependency border separately. Encode the valid head span in the planner-facing `tile_gradient_lost` field. In the current prototype, the difference between tile size and head span is placed on the bottom and right because the step calculation uses the sum of the two margins on each axis.

The analytical backward walk also accumulates information through the whole chain. Its dependency region tends to spread as each convolution takes the union of the input windows of its retained outputs. The legacy probe tends to shrink its validity region as it propagates the near-maximum response mask. Those are two different operations on the same initial output region.

### Read the cache fields

| Field | Grid | Legacy cache | Standalone analytical cache |
|---|---|---|---|
| `net_stats[layer]["lost"]` | Layer output | Cumulative forward border measured through this layer. | Cumulative forward border derived through this layer. |
| `tile_output_lost` | Model output | Measured forward border of the first head. The per-head values are stored in `tile_output_lost_all`. | Derived forward border of the output. |
| `net_stats[layer]["grad_lost"]` | Layer output | Border of the backward probe arriving at this layer. | Border outside the dependency envelope arriving at this layer from downstream. |
| `net_stats[layer]["backward_valid_lost"]` | Layer input | Border of the validity mask after this layer's backward probe rule. | Border outside the dependency envelope after projecting through this layer. |
| `tile_gradient_lost` | Model input units | Final input border measured by the backward probe. Its remaining span constrains the step. | Step constraint derived from the forward-valid head span and encoded as four margins. |
| `analytical_input_dependency_lost` | Model input | — | Final dependency border from the analytical backward walk. |

### Locate the three backward values

- **`grad_lost` asks what arrives at this layer.** It is a border on the layer's **output** tensor, where `g_y` lives. Legacy records where the incoming probe is near maximum. Analytical records the bounds of the output positions that later retained outputs can depend on. At the last convolution in both examples, it starts with the forward crop at the head.
- **`backward_valid_lost` asks what this layer passes back.** It is a border on the layer's **input** tensor, where `g_x` lives. Legacy records the mask after the layer's backward probe rule, including the overlap trim where applicable. Analytical records the dependency envelope after expanding through the layer's input windows. In this CNN, layer 2's `backward_valid_lost` is layer 0's `grad_lost`. Both values describe the intermediate feature map between those convolutions. Each value already includes geometry carried from farther downstream.
- **`tile_gradient_lost` asks what bound the tile planner should use.** It lives at the cache level in image pixels. Legacy takes the final probe border at the model input, so it equals the first convolution's `backward_valid_lost` here. Analytical records how much of the tile size exceeds the valid head span, expressed in input units. Its first layer's `backward_valid_lost` instead equals `analytical_input_dependency_lost` and describes where gradients can reach.

Return to the eight-position tile. Legacy has two lost positions at each end of its input mask, giving a backward span of `8 − 2 − 2 = 4`. Analytical has six forward-valid output positions at stride 1, giving a step bound of 6. The analytical cache encodes that bound as a total margin of `8 − 6 = 2` and places it on the trailing side. The same cache can therefore report **zero dependency loss** at the model input and **two pixels of step margin**. The first number tells you where this tile's outputs can contribute gradients. The second tells you how far you can move a fixed-size tile before its valid output interval would leave a gap.

### See which values the engine uses

- **Planning** uses the forward spans, `tile_gradient_lost`, and applicable per-layer bounds, including convolution's `grad_lost`. It converts each bound to input pixels and respects sampling alignment.
- **Forward stitching and backward seeding** use the forward head crop and tile placement to identify valid global outputs. Backward assigns each output position to a tile so each upstream gradient is used once.
- **Convolution replay** computes gradients from those owned outputs. It uses a crop based on `grad_lost` for traversal bookkeeping, including paths used by saliency and diagnostics. The input, weight, and bias gradients are computed from the full incoming gradient tensor before that bookkeeping crop.
- **`backward_valid_lost` and `analytical_input_dependency_lost`** expose the propagation results in this convolution example. Other layer implementations can use `backward_valid_lost` during replay, including certain upsampling modes. The analytical model-input dependency field is diagnostic in the current prototype.

## 4. Work through the two models

The single convolution isolates the border behavior of one operator. The small CNN checks what happens when the backward walk crosses several layers, including a change in spatial resolution. The numeric layer names are the indices in each `nn.Sequential`.

```python
from torch import nn

single_conv = nn.Sequential(
    nn.Conv2d(3, 4, kernel_size=3, padding=1),
).eval()

small_cnn = nn.Sequential(
    nn.Conv2d(3, 8, kernel_size=3, padding=1),              # 0
    nn.ReLU(),                                            # 1
    nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1),   # 2
    nn.ReLU(),                                            # 3
    nn.Conv2d(12, 4, kernel_size=3, padding=1),             # 4
).eval()
```

Both use zero padding, dilation 1, and biases. For a `128×128` input tile, the single convolution's output is `128×128` and the small CNN's output is `64×64`.

### Single convolution

| Field | Legacy | Analytical |
|---|---|---|
| Layer 0 `lost` | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` |
| `tile_output_lost` | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` |
| Layer 0 `grad_lost` | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` |
| Layer 0 `backward_valid_lost` | `(2, 2, 2, 2)` | `(0, 0, 0, 0)` |
| `tile_gradient_lost` | `(2, 2, 2, 2)` | `(0, 0, 2, 2)` |

Along either axis, the retained outputs are indices `1…126`. Their three-tap windows reach every input from `0…127`. The legacy probe reaches its interior maximum at positions `2…125`, where each input receives the full number of contributions. This gives a legacy backward span of `128 − 2 − 2 = 124` and an analytical step bound of `128 − 0 − 2 = 126`.

### Small CNN

Both caches report forward `lost = (1, 1, 1, 1)` at layers 0 and 2, `(2, 2, 2, 2)` at layer 4, and `tile_output_lost = (2, 2, 2, 2)`. Follow the backward rows in execution order from layer 4 to layer 0.

| Field | Legacy | Analytical |
|---|---|---|
| Layer 4 `grad_lost` | `(2, 2, 2, 2)` | `(2, 2, 2, 2)` |
| Layer 4 `backward_valid_lost` | `(3, 3, 3, 3)` | `(1, 1, 1, 1)` |
| Layer 2 `grad_lost` | `(3, 3, 3, 3)` | `(1, 1, 1, 1)` |
| Layer 2 `backward_valid_lost` | `(8, 8, 9, 9)` | `(1, 1, 2, 2)` |
| Layer 0 `grad_lost` | `(8, 8, 9, 9)` | `(1, 1, 2, 2)` |
| Layer 0 `backward_valid_lost` | `(9, 9, 10, 10)` | `(0, 0, 1, 1)` |
| `tile_gradient_lost` | `(9, 9, 10, 10)` | `(0, 0, 8, 8)` |

The final head keeps indices `2…61` along each axis. After layer 4, the legacy probe keeps `3…60`, and the analytical projection reaches `1…62`. At layer 2, stride 2 puts the legacy probe's first and last maximum-response positions at `7` and `119`. The overlap trim moves the bounds to `8…118`. Layer 0 then produces `9…117` at the model input. The analytical chain reaches `0…126` at the model input. The trailing border on each axis is one cell because the last input index is `127`.

For the step, the planner takes the tightest applicable bound from valid output spans and backward spans, then aligns it to the sampling grid. The calculations below apply independently to height and width.

| Calculation | Legacy | Analytical |
|---|---|---|
| Valid forward head span | `(64 − 2 − 2) × 2 = 120` | `(64 − 2 − 2) × 2 = 120` |
| Tile-level backward bound | `128 − 9 − 10 = 109` | `128 − 0 − 8 = 120` |
| Tightest bound, including per-layer checks | `109` | `120` |
| Aligned nominal step | `floor(109 / 2) × 2 = 108` | `floor(120 / 2) × 2 = 120` |

The analytical `0…126` dependency interval spans 127 input cells. The `120`-pixel step comes from the 60 *valid output positions* at spacing 2. Several output positions can depend on the same input, so these spans answer different questions.

## 5. Follow the real forward and backward passes

Consider a one-dimensional three-tap convolution. Input `x[k]` contributes to outputs `y[k−1]`, `y[k]`, and `y[k+1]`. Suppose tile A owns the first two outputs and tile B owns the third. With unit weights and unit upstream gradients, tile A contributes 2 to the gradient at `x[k]` and tile B contributes 1. Their sum is 3, the same as the full-image gradient.

1. **Run tile forwards and stitch valid outputs.** The engine chooses aligned tile origins from the cache, runs the real model on each tile, and places valid crops into the full output tensor. Crops may overlap in the current dense forward implementation. If both tiles compute that output with the full context, the values agree.
2. **Differentiate the stitched result.** Compute the loss on the reconstructed output. Its derivative supplies one global upstream gradient for each output position.
3. **Replay the tiles and seed owned outputs.** The engine reruns each tile to rebuild the activations needed for backward. It selects a unique owner among tiles with a valid copy of each output and supplies that tile with the corresponding slice of the real upstream gradient.
4. **Sum contributions.** Each tile uses the chain rule for its owned portion of the upstream gradient. Linearity in that gradient means the sum of these backward passes gives the same derivative as feeding the complete upstream gradient into the untiled model, provided the tile computations have the same dependencies as the corresponding full-image outputs. Overlapping input gradients are added at the same image coordinates. Weight and bias contributions accumulate on the shared parameters.

The two caches can choose different tile origins and divide that same sum into different groups. Since floating-point addition can round differently when grouped differently, numerical comparisons use a tolerance.

## 6. Run and interpret the comparison

Run this command from the repository root in an environment with PyTorch and Lightstream's dependencies.

```bash
python -m examples.tiling.compare_analytical_cnn --tile-size 128
```

The example runs both models on CPU in FP64. It builds a standalone FX cache for forward and backward, installs it in cache-only mode, and measures a legacy cache independently. The report shows cache geometry, tile plans, FP64 errors, and a final verdict for each comparison. Use `--verbose` for per-layer geometry, full tile origins, and more parameter diagnostics.

Both streaming engines start with the same parameters as the untiled model and receive the same image and upstream gradient. By default the script compares both tiled paths against untiled PyTorch and directly against each other. It checks the forward output, input gradient, and all trainable parameter gradients. The defaults are `rtol=1e-10` and `atol=1e-11`. Each streaming path must cross a tile seam. Cache field differences are diagnostic. Use `--compare analytical-vs-untiled` to isolate that pair and `--strict` to fail on numerical differences outside tolerance. See `examples/tiling/README.md` for ResNet commands, probe options, and a recipe for adding a model.

### Recorded FP64 output on a `384×416` image

These are the maximum absolute errors from the recorded run, using `128×128` tiles. Both cache paths used 16 tiles for each model.

| Model | Quantity | Legacy | Analytical |
|---|---|---:|---:|
| Single convolution | Forward output | 0 | 0 |
| Single convolution | Input gradient | 8.88178e-16 | 4.44089e-16 |
| Single convolution | Layer 0 weight gradient | 2.38742e-12 | 2.16005e-12 |
| Single convolution | Layer 0 bias gradient | 1.70530e-13 | 1.13687e-13 |
| Small CNN | Forward output | 0 | 0 |
| Small CNN | Input gradient | 1.11022e-16 | 8.32667e-17 |
| Small CNN | Layer 0 weight gradient | 9.59233e-14 | 8.52651e-14 |
| Small CNN | Layer 0 bias gradient | 1.42109e-14 | 2.13163e-14 |
| Small CNN | Layer 2 weight gradient | 1.27898e-13 | 9.94760e-14 |
| Small CNN | Layer 2 bias gradient | 1.42109e-14 | 3.55271e-14 |
| Small CNN | Layer 4 weight gradient | 1.13687e-13 | 1.13687e-13 |
| Small CNN | Layer 4 bias gradient | 2.27374e-13 | 1.13687e-13 |

Both FP64 execution comparisons passed. That older version of the script exited with an assertion because it also required exact `Lost` equality. The current script reports those same kinds of geometry differences and uses the execution checks to determine the result.

### Choose the image size for the question you want to test

Use `--image-height` and `--image-width` to change the default `368×368` image. Both dimensions must be even and at least as large as the tile, and at least one must exceed it. For a single axis in this example, the grid uses `ceil((image size − tile size) / step) + 1` tiles when the image is larger than one tile, and shifts the final tile to an aligned image edge. Equal tile counts can hide different seam locations. The table shows layouts for the small CNN with `128×128` tiles.

| Input image | Legacy layout | Analytical layout | What it exercises |
|---|---|---|---|
| `192×224` | 4 tiles | 4 tiles | Both plans have row origins `0, 64` and column origins `0, 96`. This checks streaming on the same layout. |
| `384×416` | 16 tiles | 16 tiles | Row origins are `0, 108, 216, 256` for legacy and `0, 120, 240, 256` for analytical. Columns follow the same interior spacing and end at `288`. This checks different interior seams. |
| `368×368` | 16 tiles predicted | 9 tiles predicted | The last origin is `368 − 128 = 240`. The grid needs `ceil(240 / 108) + 1 = 4` tiles per axis for legacy and `ceil(240 / 120) + 1 = 3` for analytical. This is the default configuration. |

The `16 → 9` prediction is 44% fewer tile forwards and backward replays at the same tile size. That could reduce redundant halo processing. Wall-clock time and peak memory are separate measurements. Any speedup depends on the work each tile does and on whether wider spacing changes the number of tiles for the image sizes that matter.

## Scope and implementation map

The CNN example uses two single-input, single-output convolutional models with explicit zero padding. The ResNet example applies the standalone FX cache to residual graphs. The ConvNeXt Atto example exercises depthwise windows, channel-only LayerNorm and scaling, and layout permutations. These pointwise operations preserve the spatial support and add no border loss. Broader analytical coverage requires rules for operators such as resampling and reduction in segmentation and SSHR and neighborhood attention in NAT. Use the same execution-parity criterion when adding support for these models.

| File in the repository | What to read there |
|---|---|
| `examples/tiling/compare_analytical_cnn.py` | Single convolution and small CNN definitions and CPU entry point. |
| `examples/tiling/compare_analytical_resnet.py` | ResNet feature extractors and CPU and CUDA entry point. |
| `examples/tiling/compare_analytical_convnext.py` | Selectable ConvNeXt backbones through their final spatial feature stage. |
| `examples/tiling/_comparison.py` | Shared execution of selected cache and parity checks. |
| `examples/tiling/_reporting.py` | Tile summaries, numerical comparisons, and final verdicts. |
| `examples/tiling/_probes.py` | Optional spatial trace of a convolution coefficient. |
| `lightstream/core/engine/tile_geometry_measurement.py` | Legacy forward and backward probes and the shared step calculation. |
| `lightstream/core/analytical_geometry/{graph,rules,backward}.py` | FX evaluation, convolution geometry, and the analytical backward walk. |
| `lightstream/core/engine/image_tile_plan.py` | Tile origins and image-edge alignment. |
| `lightstream/core/engine/tiled_backward.py` | Replay and ownership of head outputs. |
| `lightstream/core/layers/conv.py` | Convolution gradient accumulation and traversal bookkeeping. |
