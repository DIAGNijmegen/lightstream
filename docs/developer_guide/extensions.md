# Extend Lightstream outside the package

Suppose a signal model normalizes three channels at each pixel, takes every second sample and reports the mean squared signal over a mask. Which part needs a new tile rule? Only the sampler changes the grid. The normalization needs an axis check. The mean needs a numerator and count. We will also add a layer that selects its implementation at a tile boundary.

Copy the Python blocks on this page **in order into one file** called `signal_example.py` outside the repository. Use an installed Lightstream checkout and CUDA. The last block compares a strict cache hit against a separate native model. All declarations are local to the script.

## Start with the graph FX sees

```python
import copy

import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.analytical_geometry.errors import (
    UnsupportedGeometryError, UnsupportedTileError,
)
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.operators.pointwise.common import (
    PointwiseGeometry,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.operators.spatial.window import (
    window_dependency_loss, window_geometry,
)
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import production_registry
from lightstream.core.reducers import AdditiveReducer


if not torch.cuda.is_available():
    raise SystemExit("This example requires CUDA")

registry = production_registry()


class Gate(nn.Module):
    def forward(self, image):
        return image * torch.sigmoid(image)


class Wave(nn.Module):
    def forward(self, image):
        return torch.sin(image)


with torch.device("cuda"):
    composite = Gate()
    wave = Wave()

assert [call.kind for call in trace_calls(composite, registry).calls] == [
    "call_function", "call_function",
]

try:
    trace_calls(wave, registry)
except ValueError as error:
    assert "call_function" in str(error) and "sin" in str(error)
else:
    raise AssertionError("This example expects sin to need a rule")

registry.register_function(torch.sin, geometry=PointwiseGeometry())
assert trace_calls(wave, registry).calls[0].registration.geometry is not None
assert production_registry().resolve_function(torch.sin) is None

registry.register_module(Gate, geometry=PointwiseGeometry(), leaf=True)
assert trace_calls(composite, registry).calls[0].registration.leaf
```

`Gate` needs no registration. FX sees a sigmoid and a multiplication. `Wave` exposes an unsupported function. Registering exactly `torch.sin` works because the function reads one position and leaves the grid unchanged. A method call such as `image.sin()` has a different target and needs `register_method("sin", geometry=PointwiseGeometry())` if you use it.

Registering `Gate` with `leaf=True` makes it opaque to FX; its provider must describe the entire gate. The former keep-module options have been retired.

`production_registry()` returns fresh rules **and installation bindings** for the supported operators. Pass your copy explicitly to [preparation](../modules/preparation.md). `default_registry()` contains geometry defaults alone. An empty `OperatorRegistry()` starts with neither. Registry copies have independent mappings but share provider instances, so never save analysis results on a provider.

### Register a pointwise activation

A plain `PointwiseGeometry()` declares that module options do not affect spatial
geometry. Register an opaque activation once on your own registry:

```python
class MyActivation(nn.Module):
    def forward(self, image):
        return torch.tanh(image)

registry.register_module(MyActivation, geometry=PointwiseGeometry(), leaf=True)
```

`nn.Tanh` is already registered. For several targets sharing a rule, use
`registry.register_modules(FirstActivation, SecondActivation, geometry=PointwiseGeometry(), leaf=True)`.
For the decorator form, use a fresh registry because `MyActivation` is already
registered above. The decorator constructs a zero-argument provider once and
returns its class unchanged:

```python
decorated_registry = production_registry()

@decorated_registry.register_module(MyActivation, leaf=True)
class StatelessActivationGeometry(PointwiseGeometry):
    geometry_independent = True

    def cache_fingerprint(self):
        return ()
```

Function and method registrations support the same direct and decorator forms.
The streaming-layer decorator is shown below. Copies have independent mappings.

If a module option affects geometry or validation, describe it explicitly with
`module_configuration=lambda module: (module.axis,)` in the registration, or
implement a data-only `cache_fingerprint()` on the module. These declarations
must return explicit data, not `None`. A custom provider must also supply a version and a data-only provider `cache_fingerprint()`.
Do not use the stateless declaration for a geometry-dependent operation.
Changing a declared option invalidates strict cache reuse.

### Resolve the exact target

Use `registry.resolve_module(type(layer))` for a module, `registry.resolve_function(torch.sin)` for a function or `registry.resolve_method("sin")` for a method. Module matching is exact unless you opt into `include_subclasses=True`. A conflicting inherited match or a duplicate target raises during resolution or registration. Reserve `replace=True` for an intentional override in your own copy.

An unregistered user composite normally expands. Registering a module with `leaf=True` is a promise that its complete behavior matches the supplied geometry. A missing rule on an opaque node stops tracing. A provider with no version fails later, while building the fingerprint. Those failures require different fixes.

## Validate a channel normalization

A channel RMS divides each vector by its root mean square with a small stabilizer. Reducing the width instead would mix positions across a seam. The validator below checks layout and axis even though both versions preserve the array shape.

```python
class ChannelRMS(nn.Module):
    def __init__(self, axis=1, eps=1e-6):
        super().__init__()
        self.axis = axis
        self.eps = eps

    def forward(self, image):
        power = image.square().mean(dim=self.axis, keepdim=True)
        return image * torch.rsqrt(power + self.eps)

    def cache_fingerprint(self):
        return ("channel-rms", self.axis, self.eps)


def validate_channel_rms(context, source):
    if source.layout != "NCHW" or context.configuration.axis != 1:
        raise UnsupportedGeometryError(
            context.target, context.call_id, "RMS must use only NCHW channels",
            "choose axis=1 and place channels second",
        )


@registry.register_module(ChannelRMS, leaf=True)
class RMSGeometry(PointwiseGeometry):
    version = 1

    def __init__(self):
        super().__init__(validate=validate_channel_rms)

    def cache_fingerprint(self):
        return ("nchw-channel-axis", self.version)
```

`leaf=True` makes the call opaque. Its native forward runs on real tiles. The decorator constructs a provider once from the zero-argument class and returns that class unchanged. The configured validator reads the module for the current call from `context.configuration`. Inheriting pointwise geometry retains the spatial input dependency and the unchanged size rule.

The module describes its own options. The provider describes its rule, including the validation policy. A custom callable attached to a built-in provider needs a verifiable identity too. The explicit provider fingerprint here lets the cache identify the policy without serializing Python code.

Try changing the normalization axis to 3 in the model below. On a cold preparation the validator should identify the failing invocation and recommend axis 1. Both choices return the same shape. Only the channel reduction can reproduce the full model without access to the rest of the row.

## Teach the planner a new size rule

`PickEven` selects indices 0, 2, 4 and so on. With stride two, a 16-pixel input produces eight positions. The last retained query reads input index 14. Index 15 lies outside its dependency envelope. An odd extent of 17 produces nine positions because index 16 is also sampled.

```python
class PickEven(nn.Module):
    step = 2

    def forward(self, image):
        return image[:, :, ::self.step, ::self.step]

    def cache_fingerprint(self):
        return ("even-samples", self.step)


class PickGeometry(GeometryOperator):
    version = 1

    def tile_rule(self, call):
        return TileRule.window(1, stride=call.configuration.step)

    def cache_fingerprint(self):
        return ("sample-from-index-zero", self.version)

    def forward(self, context):
        source, = context.operands
        grid = source.grid
        if grid.layout != "NCHW":
            raise UnsupportedGeometryError(
                context.target, context.call_id, "sampling expects NCHW",
                "move the two spatial axes to the end",
            )
        step = context.configuration.step
        output = window_geometry(grid, 1, step, 0, 1, grid.channels)
        lost = output.lost
        if (output.height <= lost.top + lost.bottom
                or output.width <= lost.left + lost.right):
            raise UnsupportedTileError(
                context.target, context.call_id, "no complete samples",
                "increase the tile size",
            )
        return ForwardGeometry(output, (step,), output.stride)

    def backward(self, context, forward, output_lost):
        source, = context.operands
        step, = forward.size_metadata
        lost = window_dependency_loss(
            source.grid, forward.output, output_lost, 1, step, 0, 1,
        )
        return BackwardGeometry((OperandDependency(source.binding_id, lost),))

    def output_size(self, input_sizes, metadata):
        (height, width), = input_sizes
        step, = metadata
        return (height + step - 1) // step, (width + step - 1) // step


registry.register_module(PickEven, geometry=PickGeometry(), leaf=True)
```

The planner first asks `tile_rule` for the sampling pattern on a bound `ForwardCall`. At this point there is no candidate tile or concrete grid. Read the module's static options from `call.configuration`. Use `call.input_ids` for the distinct spatial bindings in first-use order. The returned `TileRule` describes how much support the operator needs to advance by one aligned step. For example, the following check uses only metadata.

```python
from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.requirements import derive_requirements


trace = trace_calls(PickEven(), registry)
calls = bind_calls(trace)
requirements = derive_requirements(
    calls, trace.image, trace.heads, trace.paths, trace.head_groups,
)
assert requirements.minimum_tile_size == (2, 2)
assert requirements.required_input_alignment == (2, 2)
assert requirements.tile_multiple == (1, 1)
requirements.check((17, 19))
```

A stride-two sampler needs two input pixels per axis to advance its origin. Tile extents can be odd. On a 17 × 19 tile it retains nine rows and ten columns. A replay origin must still start on an even pixel. The `forward` and `backward` methods compute the concrete grid and dependencies for the chosen tile.

Use integer pairs in height, width order. `TileRule.window` takes a floor-mode kernel, stride, symmetric padding and dilation on the operand grid. A centered odd neighborhood uses `TileRule.neighborhood`. Compose stages in forward order with `.then()`. For example, `TileRule.window(1, stride=2).then(TileRule.neighborhood(3))` needs taps at positions 0, 2 and 4 to keep one central query. Five input pixels per axis suffice.

A provider that shifts windows within each dilation residue can declare `TileRule.neighborhood(3, dilation=2)`. One centered query spans five positions. Covering both residue classes needs six positions, since the first queries use `{0, 2, 4}` and `{1, 3, 5}`. The interior still loses two positions per side. In general each axis needs at least `kernel * dilation` positions and loses `(kernel // 2) * dilation` at each edge. Use this rule when the concrete provider implements that boundary behavior. The built-in neighborhood attention provider requires unit dilation.

Use `TileRule.identity()` for an unchanged grid or `TileRule.merge()` for aligned operands with a shared valid interior. Integer `TileRule.upsample` requires each scale to divide the incoming grid stride. Set `bilinear=True` for half-pixel interpolation. `TileRule.border(after=(1, 2))` adds one unused bottom row and two unused right columns in output cells. These cells supply no valid samples. Set convolution padding on the window itself.

A missing declaration raises `UnsupportedGeometryError` with the target, call ID and a request for `tile_rule(call)`. The planner cannot infer a global minimum by trying some tile dimensions. Include every rule setting in the cache identity. Here `PickEven.cache_fingerprint()` includes the sampling step. If the provider owns a configurable sequence, include `rule.fingerprint()` in its own fingerprint.

The one-tap window uses kernel 1, padding 0 and dilation 1. Its local stride is two positions on the source grid. The new grid's stride and alignment use input-image pixels. On a unit grid the doubled origin stays zero. All four losses are counted in positions on the grid they describe. Reverse propagation records the enclosing source range, including the gaps between selected taps. Ordinary indexing autograd sends zeros to those gaps.

When constructing a `Spatial` grid, explicitly carry or calculate `phase` in
doubled input-pixel coordinates. For a unary operation that keeps stride and
resampling unchanged, an omitted phase is inferred from the source phase and
the change in origin. This preserves legacy providers that reconstruct grids.
For resampling, stride changes or multiple spatial operands, return an explicit
phase; the planner cannot safely infer it. `dataclasses.replace` retains the
source phase unless you override it. Update your provider cache fingerprint if
you change its phase formula. Existing analytical caches use a new schema and
must be regenerated when the cache schema changes.

The graph supplies stable binding IDs. This provider accepts exactly one spatial operand. For a rule with several operands, resolve references from `context.args` and `context.kwargs` with `context.resolve`. Account for repeated uses, positional order and literal constants. Emit a dependency for each distinct spatial binding. Never route a dependency to a number.

`size_metadata` holds the tuple `(2,)`. The runtime calls `output_size` with full-image height and width pairs in operand order. Do not retain the FX context, input tensors or a closure in metadata. A warm plan resolves a live provider from the new registry and supplies the same tuple. See [the window arithmetic](../tiling_systems.md#find-the-valid-interior) for more general receptive fields.

The geometry helper works in input pixels for grid stride and in doubled input coordinates for the origin. `Lost` uses grid positions in top, left, bottom, right order. The 16-pixel source has a dependency interval of `[0, 15)`, so the input loss is one on the trailing side. The output grid has zero invalid positions and stride two. The safe step is 16. A one-pixel tile would have a span of two but cannot support aligned final starts. Use at least two input pixels per axis.

## Install a specialized layer

Use native execution for most pointwise calls. Here a small calibration layer demonstrates how to precompute a coefficient at installation and check that each invocation uses the active tile. The native operation multiplies by a fixed scalar. The installed version folds the division once. It has no learnable state, buffers, children or custom hooks.

```python
class Calibration(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        if divisor not in (2, 4):
            raise ValueError("use a divisor of two or four")
        self.divisor = divisor

    def forward(self, image):
        return image / self.divisor

    def cache_fingerprint(self):
        return ("calibration", 1, self.divisor)


@registry.register_streaming_layer(geometry=PointwiseGeometry(), leaf=True)
class TiledCalibration(nn.Module):
    reference_type = Calibration

    @classmethod
    def from_reference(cls, module, geometry):
        layer = cls()
        object.__setattr__(layer, "_native", module)
        layer.gain = 1.0 / module.divisor
        layer.active = None
        layer.training = module.training
        return layer

    def begin_tile(self, context):
        self.active = (context.phase, context.index)

    def forward(self, image):
        if self.active is None:
            raise RuntimeError("calibration requires a tile scope")
        return image * self.gain

    def end_tile(self, context):
        self.active = None

    def to_reference(self):
        self._native.training = self.training
        return self._native
```

The decorator reads `reference_type` from the replacement class. For direct registration, remove the decorator and call `registry.register_streaming_layer(TiledCalibration, geometry=PointwiseGeometry(), leaf=True)` after the definition. Choose one form. The transaction supplies a `ForwardGeometry` binding for this external layer and restores the original module object on disable. The unregistered reference avoids adding a duplicate child to the state dictionary.

Built-in conversions retain separate transfer paths: convolution, interpolation and reducer adapters restore different reference objects, while channel normalization retains its child and LayerScale retains its parameter bindings. Hook dictionaries are shared to keep removable handles valid. Check both installation and restoration before consolidating these paths.

A trainable replacement must share the original parameters and buffers, retain aliases, dtype, device, modes, registrations and hooks, and restore the current state to the original object. Check optimizer identity across disable and enable. The fixed scalar here keeps the example focused on tile lifetime. For a parameterized implementation see `lightstream/core/layers/conv.py`.

### Choose callback scope

| Begin and matching end | Arguments | Appropriate state |
| --- | --- | --- |
| `begin_image` and `end_image` | `plan` | Image dimensions, traversal and resources shared with delayed replay |
| `begin_pass` and `end_pass` | `plan, phase` | Accumulators for one `forward` or `backward` pass |
| `begin_tile` and `end_tile` | `context` | One tile's zero-based index, phase, plan and `input_box` in input pixels |

Implement only the callbacks you need. The engine discovers them at installation. Every participating layer sees the same tile context. The box records input coordinates and image boundary flags. If custom autograd needs them, save the coordinates for that invocation instead of reading a mutable layer cursor later. Successful begins unwind in reverse order, including on exceptions. Inference ends the image after forward. Training keeps it open through the matching replay. A second image cannot take over a pending training step.

During manual training the `forward` phase runs without recording a full image graph. The `backward` phase reruns the module on the saved origins with autograd enabled. End-of-tile cleanup follows that tile's differentiation. Call `engine.release_slide_state()` to abandon a pending pass. Call `engine.disable()` between images to restore native objects and `engine.enable()` to rebuild bindings. Avoid sharing one specialized module across FX invocations with conflicting geometry.

## Return a masked mean square

For each channel, save the sum of squares and a count. Combining those two statistics across tiles weights a shifted final tile by its actual number of owned samples. A tile mean would give a short crop the same weight as a full one.

```python
class MeanSquare(AdditiveReducer):
    def cache_fingerprint(self):
        return ("mean-square", 1, self.mask_resize, self.mask_resize_mode)

    def compute_tile_statistics(self, values, valid_mask=None):
        selected = torch.where(valid_mask, values, 0.0)
        return (selected.square().sum((-2, -1), keepdim=True),
                valid_mask.to(values.dtype).sum((-2, -1), keepdim=True))

    def compute_image_result(self, total, count):
        return total / count.clamp_min(1)


class Signal(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(3, 3, 1)
        self.gate = Gate()
        self.wave = Wave()
        self.norm = ChannelRMS()
        self.calibration = Calibration(2)
        self.sample = PickEven()
        self.reduce = MeanSquare(accumulator_dtype=torch.float64)

    def forward(self, image, mask=None):
        value = self.wave(self.gate(self.project(image)))
        value = self.calibration(self.norm(value))
        return self.reduce(self.sample(value), mask=mask)
```

The production registry already binds subclasses of `AdditiveReducer` to `ReducerAdapter`. The native reducer receives the same mask as the tiled model. Its first payload has shape `(N, C, H, W)`. A valid mask of shape `(N, 1, H, W)` broadcasts over channels. The adapter intersects it with the owned region, sums compact statistics and returns one public tensor of shape `(N, C, 1, 1)`. An empty domain yields zero. For a nonempty selection of size `n`, replay contributes `2 * value / n` per selected sample for unit upstream gradient. Excluded samples receive zero.

For two aligned inputs, accept two positional maps in `compute_tile_statistics` and send both to the same terminal module. The adapter forwards them together internally. Only the single result needs an upstream gradient. Give each public reduction its own instance. Keep the final transform differentiable and avoid per-image data on the provider. See [reducer equations](../modules/reducers.md) for additional choices.

## Check a warm hit against a native model

```python
torch.manual_seed(19)
with torch.device("cuda"):
    native = Signal().double().eval()

options = dict(tile_size=16, registry=registry, normalize_on_gpu=False,
               copy_to_gpu=False, verbose=False)
cold = prepare_streaming(copy.deepcopy(native), **options)
cache = cold.get_tile_cache()
cold.disable()
engine = prepare_streaming(
    copy.deepcopy(native), tile_cache=cache, cache_only=True, **options
)
assert engine.analytical_plan.output_sizes((38, 46)) == ((19, 23),)
assert isinstance(engine.stream_module.calibration, TiledCalibration)

image = torch.randn(1, 3, 38, 46, device="cuda", dtype=torch.float64,
                   requires_grad=True)
tiled = image.detach().clone().requires_grad_()
mask = torch.ones(19, 23, device="cuda", dtype=torch.bool)
mask[0] = False
expected = native(image, mask=mask)
with torch.no_grad():
    actual = engine(tiled, mask=mask)
upstream = torch.randn_like(expected)
expected.backward(upstream)
engine.backward(tiled, upstream)

pairs = [(actual, expected), (tiled.grad, image.grad)]
native_params = dict(native.named_parameters())
installed = dict(engine.stream_module.named_parameters())
assert native_params.keys() == installed.keys()
for name, parameter in native_params.items():
    pairs.append((installed[name].grad, parameter.grad))
for observed, reference in pairs:
    assert observed is not None and reference is not None
    torch.testing.assert_close(observed, reference, rtol=1e-9, atol=1e-11)

assert actual.shape == (1, 3, 1, 1)
assert engine.stream_module.calibration.active is None
engine.disable()
assert isinstance(engine.stream_module.calibration, Calibration)
```

The sampled grid has 19 × 23 positions. Removing one row selects `18 × 23 = 414` positions. The 16-pixel tile permits eight samples per axis. The last row starts at input pixel 22 and the last column at 30, so both axes exercise shifted ownership. FP64 tolerances allow reduction order differences. A disagreement at the final crop deserves a coordinate check before any change in arithmetic.

### Force a rejected cache hit

After the previous block, change just the provider revision on a copy of the registry. A strict hit must reject the stale instructions before installing any layer.

```python
class RevisedGeometry(PickGeometry):
    version = 2


changed = registry.copy()
changed.register_module(PickEven, geometry=RevisedGeometry(), leaf=True, replace=True)
changed_options = dict(options, registry=changed)
try:
    prepare_streaming(copy.deepcopy(native), tile_cache=cache, cache_only=True,
                      **changed_options)
except ValueError as error:
    assert "fingerprint" in str(error)
else:
    raise AssertionError("a changed sampling rule reused the old plan")
```

Changing the provider type also changes its identity. As a separate diagnostic, set `version = None` and prepare in ordinary mode. Fingerprinting should reject the missing version even when no file is requested. Omitting configuration for a geometry-dependent external module or returning a callable instead of data produces a configuration error. Include every option that affects geometry, such as a kernel, sampling offset or reduction axis. Bump the provider version when its mathematics or metadata interpretation changes.

## Test your extension

1. Start with a hand calculation on metadata. Check an interior call, a real boundary, a minimum tile and an incompatible step. The [CNN walkthrough](../concepts/cnn_walkthrough.md) shows how to derive an independent crop.
2. Repeat a strict cache hit with a fresh registry and equivalent configuration. Change one provider version and require rejection. Feed a different rectangle to the rebound size formula. A provider with missing cache identity must fail before installation.
3. On CUDA, compare the ordinary model and an independently prepared copy in the same mode. Compare structures, dtypes, shapes, missing gradients, named parameter gradients and input gradients. Exercise an empty mask, near-tile and irregular images and dimensions at least twice two valid tile sizes. Check shared parameters and one optimizer update for any trainable replacement.
4. Force a failure in a later replacement or midway through replay. Verify hook removal, restoration and cleanup. Discard partial gradients before a new optimization step. Validate again with the original unsupported branch or malformed configuration to prove the error remains actionable.

## Contribute a recipe

Keep the rule near its operator family and its contract checks under `tests/geometry/` or `tests/extensions/`. Link your example from the [custom model tutorial](../tutorials/custom_models.md) and [preparation guide](../modules/preparation.md). Describe device requirements and expected results, then check relative links, code fences and headings with `python -m mkdocs build --strict`. Coordinate navigation additions in `mkdocs.yml` with the site maintainer. See the [contributor checklist](contributing.md) for the documentation preview and example checks.

Providers may add independently proven constraints on the original input tile
using `rule.with_input_constraints(minimum=(height, width), multiple=(height, width))`.
Both are positive integers in input pixels. These constraints apply to tile
extents, not replay origins or intermediate grids. They must be necessary and
sufficient together with the stages for every tile; unsupported or coupled
constraints cannot be declared this way. Composition combines lower bounds by
maximum and multiples by least common multiple. Include the resulting rule's
`fingerprint()` in provider or module cache identity whenever its settings
can vary.