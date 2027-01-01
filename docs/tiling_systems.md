# How Lightstream plans tiles

A 32 × 32 tile can produce 32 × 32 predictions and still supply only 26 × 26 reliable predictions. The missing context lies just beyond its artificial edges. Moving the tile by 26 pixels lets its neighbor supply the next prediction with the right context.

Start with the [three-convolution CUDA walkthrough](concepts/cnn_walkthrough.md). Follow two predictions on opposite sides of a seam back to one shared input pixel. Use the rules below to choose a tile and step for a different network.

## From a model to one image

1. **Prepare the model.** [`prepare_streaming`](modules/preparation.md) traces calls with PyTorch FX, resolves their geometry rules and validates or computes a plan. It installs specialized layers after validation. The plan describes the model at the requested tile size. It can serve many images.
2. **Plan the image.** The engine evaluates the size rules at the actual image height and width. It chooses tile starts and records which sides touch the image boundary.
3. **Run forward.** For each output grid, trim artificial borders and assign each remaining global position to one tile. Copy dense predictions into the stitched result. For a terminal reducer, accumulate statistics over owned positions.
4. **Replay for gradients.** Supply output gradients to `engine.backward(image, grad)`. The engine revisits the recorded starts and differentiates each tile's owned outputs. The input slices overlap, so their gradients add.

The prepared model holds the size rules and layer bindings. A single forward owns the traversal, mask and reducer statistics needed for its replay. Use `torch.inference_mode()` for prediction only. A forward under `torch.no_grad()` can still precede manual backward. Complete replay or call `engine.release_slide_state()` before starting a different image.

## Read a feature grid

Indices start at zero. Intervals such as `[3, 29)` include 3 and exclude 29. Spatial pairs use height then width. The formulas below describe one axis at a time.

| Quantity | Unit and meaning |
| --- | --- |
| Tile origin | The first row or column of the input slice, in full-image pixels. |
| Operator stride | Positions on the incoming feature grid between successive windows. |
| Grid stride | Distance between neighboring feature positions in original input pixels. A stride-two convolution on a grid spaced four input pixels apart produces spacing eight. |
| Grid origin | Twice the input coordinate of the first grid center, relative to the tile. The doubled integer represents half-pixel centers. |
| Receptive field | The set of image positions that can affect one output. Its bounding width includes any gaps between sampled taps. |
| `Lost(top, left, bottom, right)` | Positions to discard at the four sides of the grid being described. Forward validity lives on the output grid. A backward operand envelope lives on that operand's grid. |
| Alignment | The period in input pixels that preserves the sampling phase of all relevant grids when a tile moves. |
| Safe step | The largest common aligned spacing allowed by the valid output spans, in input pixels. |

For a tile beginning at input pixel \(t\), a regular grid with stride \(S\) and stored origin \(o\) has center \(t + o/2 + jS\) at index \(j\). A two-pixel unpadded window on the input has its first center at 0.5 and stores origin 1. A padded three-pixel window with padding one stores origin 0. Shifting a stride-two sampling grid by one input pixel changes which positions it visits, even if the output shape stays the same.

## Find the valid interior

Consider a floor-mode window with kernel width \(k\), dilation \(d\), local stride \(s\) and symmetric padding \(p\) on an input grid of width \(n\). Let \([a,b)\) be the reliable part of that grid. The effective width \(e\) and array width \(m\) are

$$
e = d(k-1)+1, \qquad m = \left\lfloor\frac{n+2p-e}{s}\right\rfloor + 1.
$$

Output \(j\) reads an envelope \([js-p, js-p+e)\). Its first and last taps must both land in the reliable interval at an artificial edge. Thus the first valid index \(u\) and the **exclusive** stop \(v\) are

$$
u = \max\left(0,\left\lceil\frac{a+p}{s}\right\rceil\right),
\qquad
v = \min\left(m,1+\left\lfloor\frac{b+p-e}{s}\right\rfloor\right).
$$

The losses are \(u\) on the left and \(m-v\) on the right. The next grid has spacing \(sS\) and doubled origin \(o+(e-1-2p)S\). In a chain of ordinary windows, the bounding receptive width grows from \(R\) to \(R+(e-1)S\). Start with \(R=S=1\) and \(o=0\).

A merge such as `x + skip` needs both inputs at the same grid position. Intersect their reliable regions after checking dimensions, phase and layout. A scalar in `x + 1` imposes no spatial constraint. Resampling uses its own rule. For example, bilinear interpolation with `align_corners=False` maps output index \(j\) to \((j+0.5)/f-0.5\) on the pre-interpolation grid for scale \(f\). Use that grid for source dependencies and the finer grid for output crops.

## Trace dependencies in reverse

If replay needs the nonempty output interval \([u,v)\), the surrounding input interval for that window, clipped to the tile, is

$$
\left[\max(0,us-p),\;\min(n,(v-1)s-p+e)\right).
$$

These **dependency bounds** describe what a tile must read to differentiate the retained outputs. At a branch, take the envelope of all uses of each spatial input. For example, adjacent three-tap queries at 54 and 55 read `[53, 56)` and `[54, 57)`. The envelope is `[53, 57)`. Both queries contribute at 54 and 55, even when different tiles own the queries.

## Choose a step for every head

A dense prediction supplies one spatial grid. A terminal reducer can consume several grids, called payloads, and return a single public tensor. Its payloads need compatible shapes, strides and sampling phases. They share the intersection of their reliable regions. The engine takes the largest border loss on each side within that group.

For one axis, write \(v_h\) for the valid extent of head \(h\) in grid positions and \(S_h\) for its spacing in input pixels. Include each internal spatial payload. Let \(P\) be the least common multiple of operator alignment requirements and all head strides, in input pixels. The common step is

$$
D = P \left\lfloor\frac{\min_h(v_h S_h)}{P}\right\rfloor.
$$

For example, return the walkthrough's dense result and a separate `nn.MaxPool2d(4, stride=4)` applied directly to the image. On 32 pixels the dense head allows 26 input pixels. The pooling head has eight complete windows, so it allows \(8\times4=32\) input pixels. The smaller limit is 26. The period is four, so both heads advance by **24 input pixels**. That is 24 dense positions and six pooled positions. A step of 26 would move the pooling lattice by half a window.

The **minimum tile size** is the smallest input height and width that leave enough reliable output for one aligned step. In the example above the pooling head requires a step of four. The dense head loses six positions, so it needs at least \(6+4=10\) input pixels per axis. At nine pixels only three dense positions survive. Rounding down to the shared period gives a step of zero. At ten pixels both heads can advance by four.

Calling [`analysis = analyze_geometry(model)`](modules/preparation.md#find-a-tile-before-preparing-the-engine) propagates the registered sampling rules through the graph and works backward from the positions each head needs. You get both bounds before you choose a tile. Check `tile_multiple` for restrictions on the physical dimensions and `required_input_alignment` for the spacing of origins. Then `analysis.for_tile((height, width))` computes the grids, crops and safe step for that rectangle.

## Place a shifted edge

For a reducer with multiple spatial payloads, the usable crop is their intersection: take the largest loss on each side before deriving the safe step. For example, a width of 10 with left and right losses of 3 on opposite payloads retains 4 positions, so its unit-stride step is at most 4 input pixels. Independent dense outputs keep their own crops. Shifted final tiles may overlap, and each reducer position is claimed only once in each pass.

Geometry tracks lattice phase separately from the receptive-field center. In SSHR, each unpadded 8 × 8 average pool with stride 8 starts at a block boundary. Its first center lies 3.5 feature cells into the block. The pool preserves the incoming phase, so the upsampled weights can multiply the aligned decoder skip. A shift before pooling persists through upsampling and prevents a merge even when the shapes match. Custom geometry providers must preserve or explicitly update the phase along with the origin.

For image extent \(I\), tile extent \(T\) and safe step \(D\), one tile suffices when \(I\le T\). Otherwise the planner uses \(1+\lceil(I-T)/D\rceil\) starts. The last origin snaps to the first aligned location at or beyond \(I-T\), capped at the last image pixel. The final slice can therefore be shorter than the configured tile. Use its actual output extent in both passes. Resampling plans can require aligned image dimensions as well.

At a real image boundary, the full model would apply its boundary rule there. Keep that side of the prediction. At an artificial boundary, drop the unreliable positions. If snapping leaves two reliable copies of a query, forward and replay both assign it to the first tile that reaches it. The [shifted edge diagram](concepts/cnn_walkthrough.md#shift-the-last-tile) gives exact local and global slices.

## Reduce a masked region

Suppose a model returns a tuple of a dense map and a pooled result. The public tuple has two leaves. If the pooling rule consumes a value map and an attention map, the engine handles three spatial slots in order: dense, values, attention. Backward accepts a tuple of two gradients. The reducer turns the second gradient into contributions for both of its inputs. The caller never needs to invent an attention gradient.

A reducer receives the ordered spatial payloads for a tile. The caller sees its image-level result. For a masked mean, let \(A_t\) be the valid positions owned by tile \(t\) that also pass the user mask. For one batch item and channel,

$$
n=\sum_t |A_t|, \qquad
y=\frac{\sum_t\sum_{q\in A_t} x_q}{\max(1,n)}.
$$

Two tiles with selected values `[2, 4]` and `[9]` contribute sums 6 and 9 and counts 2 and 1. The global mean is 5. Averaging the two tile means would give 6. With unit upstream gradient, replay sends each of the three selected positions \(1/3\). Excluded positions get zero from this head. An empty selection gives zero for `MeanReducer`. A selected query can still depend on input pixels outside the mask.

Pass the model's `mask` directly to a terminal reducer by keyword. A shared mask can have shape `(H, W)`. A batched mask can have shape `(N, 1, H, W)`. Use the reducer's spatial grid unless you explicitly enable its resize policy. The engine prepares that domain before slicing it per tile. The reducer claims each position once in each pass and uses the saved full-image statistics for replay. If the model also returns a dense head, its gradient adds independently at shared features.

See the [reducer equations](modules/reducers.md) and [preparation API](modules/preparation.md). For a complete calculation with a native PyTorch reference, continue to the [CNN walkthrough](concepts/cnn_walkthrough.md).
