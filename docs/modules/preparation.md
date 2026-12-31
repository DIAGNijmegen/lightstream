# Streaming preparation

Use `lightstream.prepare_streaming` to prepare a PyTorch module or a zero-argument factory. The returned `StreamingEngine` is an `nn.Module`. Preparation resolves the model's sampling grids for one tile size. The same engine can handle different compatible image sizes.

## Find a tile before preparing the engine

Use `analyze_geometry` to find the required input height and width. It traces the graph and applies the registered rules without an image, a candidate tile or a numerical forward. Set the model mode first. A padded 3 by 5 convolution loses one row at each edge and two columns on each side. Its smallest tile has one useful output. A 64 by 96 tile leaves a 62 by 92 step.

```python
from torch import nn
from lightstream import analyze_geometry, prepare_streaming

model = nn.Sequential(nn.Conv2d(3, 4, (3, 5), padding=(1, 2))).cuda().eval()
analysis = analyze_geometry(model)
print(analysis.minimum_tile_size)  # (3, 5)
print(analysis.minimum_square_tile_size)  # 5
print(analysis.explain())
tile = (64, 96)
cache = analysis.for_tile(tile, report=print)
engine = prepare_streaming(model, tile_size=tile, tile_cache=cache, cache_only=True)
```

The example requires CUDA. Use `required_input_alignment` for the spacing of tile origins. Use `tile_multiple` for divisibility of physical tile sizes. An ordinary strided convolution can accept an odd height even when origins must be even. A decoder that upsamples complete cells can require both dimensions to be aligned. Equality with the reported minimum is legal.

Reuse the analysis for additional sizes before installing layers. Each valid request computes one concrete plan including crops, dependencies and the safe step. A blocked request identifies the output, axis and next legal extent. Repeat analysis after changing the graph, mode, provider or module configuration. The public preparation factory expects RGB. For other channel counts use `channels=` during analysis and the matching direct engine shape. Persist only the returned cache. Older plans regenerate in normal mode. Strict reuse rejects a stale schema or a different rectangle.

### Read the tile report

`analysis.explain()` identifies the public path and call that set each lower bound. Read the height and width independently. For the padded window above, a height of two leaves no complete three-row window. A width of four leaves no complete five-column window. Both replay periods are one input pixel.

Pass `report=print` to `for_tile` or use `report=messages.append` to collect the text. One successful binding returns the cache and sends one message with the chosen grid. The crop counts output positions in top, left, bottom, right order at interior seams. This example discards `(1, 2, 1, 2)` from the 64 by 96 grid. Multiply the remaining span by its stride to recover the input-pixel bound. The common `safe_step` rounds the tightest bound down to the replay period on each axis. A real image boundary can retain additional positions.

Preparation also prints one report by default (`verbose=True`) after it succeeds. It says whether the plan was generated or reused and gives the requested tile, minimum, alignment, per-head borders, usable spans and limiting safe steps. Each spatial FX call site also reports its operator, call ID and target, with forward and backward lost borders in positions on its output grid. The backward border is the dependency envelope required by downstream outputs; inactive calls are marked as such. Set `verbose=False` to skip this diagnostic. In collective preparation, only rank zero prints, after all ranks install and publication succeeds. Direct `StreamingEngine` construction defaults to `verbose=False`. An unavailable output stream does not undo a successful preparation.

For the 64 × 96 padded convolution above, the forward output border is `Lost(top=1, left=2, bottom=1, right=2)` in output positions. Its height span is `64 - 1 - 1 = 62` positions and its width span is `96 - 2 - 2 = 92`; stride one gives the same bounds in input pixels. The input replay border is `Lost(top=0, left=0, bottom=2, right=4)` input positions: the difference between tile extent and safe step is assigned to the trailing sides. The separately reported input dependency envelope describes which input positions the outputs depend on; it is not the forward output crop or an ownership boundary. For a reducer, payloads use the intersection of their usable interiors when determining spans and steps. Independent heads retain their own crops.

For a decoder with a two-pixel tile multiple and a four-pixel minimum, the preceding aligned candidate is two. A size of five clears the lower bound but cuts a source cell. Choose six. The diagnostic uses the analytical bounds for rejected requests and the selected plan for accepted requests.

## Generate a plan and require reuse

This example requires CUDA. It writes to a new temporary directory and then loads the file using a fresh model with the same configuration. A path is optional. The height and width below are in input pixels.

```python
import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from lightstream import prepare_streaming


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU()).double().eval()

with TemporaryDirectory() as directory:
    path = Path(directory) / "conv32.json"
    options = dict(tile_size=32, tile_cache_path=path,
                   normalize_on_gpu=False, copy_to_gpu=False, verbose=False)
    first = prepare_streaming(copy.deepcopy(model), **options)
    saved = first.get_tile_cache()
    first.disable()

    engine = prepare_streaming(copy.deepcopy(model), cache_only=True, **options)
    assert engine.get_tile_cache() == saved
    image = torch.ones(1, 3, 67, 83, device="cuda", dtype=torch.float64)
    with torch.inference_mode():
        output = engine(image)
    assert output.shape == (1, 4, 67, 83)
```

The three-pixel convolution preserves image size. Its valid interior on a 32-pixel tile spans 30 positions per axis. ReLU preserves that region. The file contains geometry. Trainable weights come from the second copy. Removing the temporary directory leaves the installed engine usable.

For a training loop, see [prepare a custom model](../tutorials/custom_models.md). For three convolutions and a shifted final crop, follow the [CNN walkthrough](../concepts/cnn_walkthrough.md). To register your own rule, use the [external operator guide](../developer_guide/extensions.md).

## What preparation checks

1. **Trace and resolve.** FX follows the model's Python wiring with symbolic inputs. Resolve module types, function targets and method names against a registry. Lightstream records public output paths and ordered internal reducer payloads separately. Even a warm hit must establish these bindings on the current model.
2. **Verify or calculate.** Check the schema, graph fingerprint, integrity digest and plan structure. A hit reuses geometry and binds the live size providers. A miss runs the forward geometry rules, walks dependencies backward and computes the minimum tile, alignment and safe step. No synthetic image or measured fallback is needed.
3. **Install.** Bind the resolved call sites to the current native modules, install specialized layers and attach callbacks. Treat the passed module as converted in place. Keep an independent unmodified copy if you need a reference. A failed installation rolls back replacements. A managed file is published atomically after successful setup.
4. **Plan each image.** Evaluate full-image sizes via the bound providers. The analytical plan holds the rules. Origins, claims, masks and reducer statistics belong to the current image. Complete replay or release retained state before disabling the engine.

### Select one cache source

| Input | Ordinary preparation | With `cache_only=True` |
| --- | --- | --- |
| Neither source | Compute in memory. | Reject the missing plan. |
| `tile_cache=payload` | Validate and reuse or regenerate in memory. The caller retains the original dictionary. | Reject invalid or stale data. |
| `tile_cache_path=path` | Validate and reuse or publish a regenerated plan at that path. | Require a valid existing file. Never regenerate or replace it. |
| Both | Reject conflicting inputs. | Reject conflicting inputs. |

Use `engine.get_tile_cache()` for a defensive copy. Feed it to a new `prepare_streaming` call with the **native** model and the same registry rules. `engine.load_tile_cache(saved)` is narrower. It validates the existing installed plan and can reinstall it after `disable()`. Changed layer registrations or a different plan require fresh preparation. Keep the cache separate from the model's `state_dict()`.

A current cache contains `schema`, `fingerprint`, `plan` and `digest`. The fingerprint includes graph wiring and operand order, registrations and versions, operator configuration, tile size, modes and output structure. New ordinary weight values with the same geometry can reuse the plan. A changed stride, graph edge or provider version can force regeneration. The file holds primitive data. Operators, images, autograd state and gradients stay out of it.

When a trace lifts a tensor such as `weights[0]`, Lightstream gives it a temporary name in capture order. The graph keeps the tensor after tracing releases the temporary attribute on the model. Named buffers retain their original paths. A fresh copy can reuse the same plan when the graph and metadata match. Changing an attribute path, shape or dtype still invalidates strict reuse.

### Migrate a measured cache

Preserve the old file if you still need the old revision. Choose a fresh `tile_cache_path` and prepare the native model once in ordinary mode. Persist the new plan and repeat with `cache_only=True`. A retired measured dictionary can also be supplied in ordinary mode for regeneration. Retrieve the new analytical dictionary from the returned engine. Strict mode rejects the old schema. Never rename legacy fields or copy their border values into a new plan.

### Constructor settings and callbacks

`StreamingConstructor.prepare_streaming_model()` uses the same analytical route. The public factory forwards preparation options such as `mean`, `std`, `normalize_on_gpu`, `copy_to_gpu` and `saliency`. Inputs already normalized by the caller need `normalize_on_gpu=False`. The constructor preserves model placement. Move the model to its execution device before preparation. Explicit `statistics_on_cpu=False` requires CUDA parameters or buffers and rejects a model with no device-bearing state. No placement option turns symbolic preparation into a measurement run.

On a cold or stale plan, `before_streaming_init_callbacks` run on the native module before analytical generation. Preparation restores the entry state before `after_streaming_init_callbacks`. Graph or configuration changes must survive validation against the current trace. A valid warm hit skips both callback lists. Apply permanent architecture changes in the factory, with the intended mode set before preparation. For a custom leaf, register its geometry with `leaf=True` in a [private registry](../developer_guide/extensions.md). The retired `add_keep_modules` option is rejected.

### Coordinate workers

Call preparation on every rank after initializing the group. Use the same tile size, cache source, path and strict policy. Each peer resolves its own model. Rank zero alone handles managed file access and generation. Peers validate the broadcast plan against their local bindings. A peer mismatch fails the group before publication. Successful installations are restored on coordinated failure. Capture the rank, phase and original diagnostic before retrying.

## Diagnose a preparation error

| Symptom | Inspect first | Action |
| --- | --- | --- |
| `Unsupported FX node` | The node name, kind and exact callable or method in the message. | Expand a transparent composite, or register that exact operation. For example, `torch.sin(x)` and `x.sin()` require different registrations. |
| Symbolic control flow fails | A proxy used as a Boolean, a dynamic Python loop or a shape computed from tensor data. | Move fixed decisions to configuration or encapsulate a verified local rule as a leaf. A global dependency still needs a model split. |
| Missing provider or `register geometry` | The registry passed to preparation and its leaf rules. | Use the same production registry copy for registration and preparation. A keep-list entry cannot supply missing geometry. |
| `provider version required` or unverifiable data | The provider, the external module and any validator callable. | Use an integer or nonempty string version and stable data fingerprints on external types. Exclude live objects, lambdas, tensors and nonfinite numbers. Recreate registrations in every process. |
| Empty valid interior or no positive aligned step | The failing call, input extent, lost borders and period in the diagnostic. | Increase the tile until the [smallest valid head span](../tiling_systems.md#choose-a-step-for-every-head) covers one full period. A phase mismatch at a merge requires compatible branches. |
| Alignment error at a real edge | The model's `required_input_alignment` in input pixels and any resampling. | Choose a compatible tile and pad the image to the required multiple before streaming. Account for padding in the output domain and mask. Use `validate_input_alignment=True` for an early check. |
| Cold preparation fails | The first failing trace, rule or layer constructor. | Fix the rejected assumption. Removing the cache cannot add an unsupported rule. Installation exceptions propagate without a second attempt. |
| A warm hit regenerates | Training mode, graph topology, provider configuration, tile size and the file location. | Reproduce with `cache_only=True` for a diagnostic. Restore the matching options or regenerate intentionally. An inaccessible path is an I/O error. Check permissions separately. |

For a quick source check, use a small irregular rectangle and compare to an independently copied network on CUDA. A repeated last strip points to [ownership at the seam](../concepts/cnn_walkthrough.md#shift-the-last-tile). An incorrect shape only on reuse points to the provider's metadata and rebound `output_size`.

## Public API

The direct PyTorch engine is available as `lightstream.core.engine.StreamingEngine`. Use the factory here when starting from a native model. A user-supplied registry controls exactly this preparation, including validation on a hit.

::: lightstream.core.analytical_geometry.analysis.analyze_geometry

::: lightstream.core.analytical_geometry.analysis.GeometryAnalysis

::: lightstream.streaming.prepare_streaming

## Lightning adapter

Supply an `engine_factory` to defer preparation until `setup()`. See the [interface tutorial](../tutorials/interfaces.md) for the factory pattern and [constructor reference](constructor.md) for compatibility options.

::: lightstream.pl.module.LightningStreamingModule
