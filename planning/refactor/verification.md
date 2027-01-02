# Integrated refactor evidence

**Scope.** The [E12 evidence supplement](#e12-evidence-supplement) follows the [E11 integration checkpoint](#e11-integration-checkpoint). Each result applies only to its recorded revision, environment and selection. See the [final owner decision](#final-owner-decision) for the accepted scope.

**Revision history.** [The T40R handoff](https://github.com/DIAGNijmegen/lightstream/tree/be691f12d8e78ec6cdd7ab9dad9f693e85350d03) preceded the owner’s Slurm rerun. [T48 #431](https://github.com/DIAGNijmegen/lightstream/issues/431) records subsequent corrections and the scope at that checkpoint. Stephan later [approved T49](#final-owner-decision).

**Private extension replay.** The owner cleared the three focused gradient checks. The [preparation selection](#sampled-convolution-replay) then exposed two failures before gradient comparison. The corrected replay path awaits an owner run.

**CUDA reducers.** Stephan reported 173 passes, 14 failures and three deselections on an unspecified revision. One custom count reducer lacked a cache identity. Eight cases assumed a shifted right edge even when a stride-two grid ended on a full step. Five stopped at functional Softplus during tracing. The [focused CUDA group](../../MANUAL_CHECKS.md#reducer-parity-on-cuda) retains the native derivative comparisons and both mask resolutions. Owner verification of these changes and private extension replay remains open.

**Repeated FX capture.** [Owner engine and model report](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8127490789) reported 73 passes, one failure and 13 deselections. The excerpt omitted the revision. The resampled gate passed the wrapper and operator geometry comparison. Strict preparation then rejected the fingerprint before replay. The [focused CUDA case](../../MANUAL_CHECKS.md#engine-and-model-parity-on-cuda) remains owner-run and unverified. Keep the two-GPU prediction case separate. Its one-device run stopped at the hardware check.

**T40W rerun.** [Stephan reported](https://github.com/DIAGNijmegen/lightstream/issues/425) the focused strict resampled gate still failed at `acffdd2` on CUDA in the focused rerun. The failure preceded replay and leaves output, gradient and optimizer parity open. The preliminary geometry inspection uses a separate FX tracer. T40X scopes temporary attributes there too and reports the first differing fingerprint field without exposing cache contents. The same [FP64 case](../../MANUAL_CHECKS.md#engine-and-model-parity-on-cuda) remains owner-run and unverified.

## Evidence by environment

A receipt applies to its linked revision and selection. A deselected case never ran. A skipped case provides no result for its device. Counts in the second column are passes unless the entry explicitly says otherwise. Each row links to the original public report.

| Revision and check | Result | Environment and operator |
| --- | --- | --- |
| [T09 · 0eb46458f0](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8102921681) | 6 passed | Laptop data checks by Stephan |
| [T19 · 03457953ad](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8103608116) | 21 passed | Laptop data checks by Stephan |
| [T22 · c750fece53](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8104155769) | 22 passed, 4 CUDA skipped | Laptop data checks by Stephan |
| [T23 · eca7395b19](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8105234662) | 62 passed, 23 deselected | Laptop data checks by Stephan |
| [T33 · f4794b3be2](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8106667410) | 7 passed, 14 deselected | Laptop data checks by Stephan |
| [T35 · 2b9fb6ae77](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8117630613) | 4 passed, 4 deselected | Laptop data checks by Stephan |
| [T40 · ef0d522f13](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8119174906) | 66 passed, 97 deselected | Laptop data checks by Stephan |
| [T47 · 20ed84df75](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8120322618) | Engine and preparation 60 passed, 2 failed, 13 deselected. Constructors 2 passed. Layers 76 passed, 1 failed, 87 deselected. | Laptop data checks by Stephan |
| [T47R · 76826eef87](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8120667730) | 2 passed, 1 failed in the focused rerun | Laptop data checks by Stephan |
| [T35R · d25752f1af](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8120904761) | 3 passed in 0.19 s on the same selection | Laptop data checks by Stephan |
| [T30–31 · 506b46cf3e](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8100706682) | 2 passed, 0 skipped | CUDA FP64 smoke by Stephan |
| [cd7ec90040](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8101141471) | 2 passed, 0 skipped | Historical CUDA FP64 smoke by Sol |
| [T22 · c750fece53](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8105275537) | 4 passed, 0 skipped | CUDA FP64 preparation by Sol |

The smoke pair checks shifted residual parity and root convolution gradients. Sol's historical dispatches used the authorization in effect at the time. The [v2 listener](interactive-gpu.md) is now offline. This report has no v2 result for T46 or T48. Optional attention and the owner commands below stay with Stephan.

### Regression follow-up

| Reported failure | Responsible change and focused evidence | Expected behavior |
| --- | --- | --- |
| Cache installation and dilated backward overlap | [T47R #479](https://github.com/DIAGNijmegen/lightstream/pull/479) fixed both fixtures. [Two passed](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8120667730) on the first rerun. | A stride-two convolution supplies the grid for twofold interpolation. The backward border and safe step use the effective dilated kernel. |
| Shifted final crop in the dilated attention fixture | The corrected T47R guard exposed a T35 call-site error. [T35R #481](https://github.com/DIAGNijmegen/lightstream/pull/481) passed the shared three-node selection. | `bind_image` calls `tile_grid` with `step_height` and `step_width` and preserves the plan's `valid_input_height` and `valid_input_width`. A 9 × 11 tile on 18 × 21 has step (5, 7) and ends at (9, 10). |

For a recurrence use [the three original selectors](../../MANUAL_CHECKS.md#analytical-setup-after-probe-retirement) and record the first failing node and traceback. The additional [live planning control](../../tests/engine/test_live_planning_data.py) checks 12 ordered starts on a 21 × 41 image, independent step axes, the snapped origin (10, 28), repeated traversal, head order and a smaller single-tile image. The three historical passes leave that new control open.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_engine_config_cache.py::test_install_and_restore_every_supported_layer_type tests/engine/test_engine_config_cache.py::test_backward_plan_uses_dilated_effective_kernel_for_overlap tests/layers/test_streamingneighborhoodattention.py::test_dilated_fixture_residue_envelope_and_shifted_final_crop
```

### Owner CUDA layer report after T46C

On [the T46C checkout](https://github.com/DIAGNijmegen/lightstream/tree/806f7fd4f5b677d9523ae9677568acd62c9bbc8d), Stephan reported **16 failures** with `python -m pytest -ra -v -m "cuda and not natten and not cuda_integration" tests/layers` on Slurm. [Owner receipt](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8124809697) supersedes the earlier candidate for layer parity. The laptop controls selected only layer metadata. The owner supplied a traceback for the residual input gradient. The cause of the eleven device errors is inferred from source pending their individual traces.

| Reported cases | Correction and remaining evidence |
| --- | --- |
| 11 device errors across branches, tied convolutions, normalization and reducer scaling | Backward builds the stride factor on the saved metadata device. The FP64 control exercises host and CUDA cursors for aliased weights. Confirm all 11 on CUDA. |
| Two rejected LayerScale graphs | Register the exact functional `torch.relu` target with the pointwise rule. Reject the mutating variant. Check the registry and both application gradients. |
| One neighborhood cache failure | Reload the plan when idle. Require a second reload to fail while the same image awaits replay, then verify every gradient and restoration. |
| One nearest resize failure | Supply a stride-two projection before doubling. Keep rejecting a fractional grid. |
| One attention residual mismatch | Input gradient disagreed at 288 of 912 positions, maximum absolute difference 0.3397355 at (0, 2, 11, 12). Scale parity was never reached. Keep the FP32 tolerances intact. Compare the independent FP64 padded windows before attributing any difference to rounding. |

### Shifted gradient follow-up after T40R

Stephan’s [Slurm rerun](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8125533653) targeted [#486 at `be691f12d8`](https://github.com/DIAGNijmegen/lightstream/tree/be691f12d8e78ec6cdd7ab9dad9f693e85350d03). The console and saved logs show the new cases. They omit the Git SHA and hardware version lines. Treat the revision as the target until a matching checkout receipt arrives. Linux, Python 3.12.3, pytest 9.1.1.

| Selection | Owner result | Interpretation |
| --- | --- | --- |
| T40R layer controls | 14 passed, 1 failed, 1 deselected in 5.31 s | The four branches, three shared convolution controls, two ordinary normalization cases, all three layer-scale checks, attention cache replay and nearest doubling passed. The one failure is the scale parameter in the shifted channel normalization case. |
| FP32 residual and FP64 reference | 2 failed, 7 deselected in 1.61 s | FP32 input parity still failed at 288 of 912 positions. The FP64 output passed for 11 × 13. Its input derivative failed at 912 of 912 positions with peak absolute error 0.50283 at (0, 2, 2, 7). The assertion prevented the scale and second-grid comparisons. |

The normalization replay preserved zero gradients outside tile ownership. Its hand sums matched the replayed scale and bias before the full-image scale comparison failed. Those sums reuse the replay upstream and normalization formula. To separate projection from normalization, contract the 1 × 1 weight with the original output gradient in FP64, then differentiate the native normalization for each upstream. The previous failure message omitted its numerical size.

At (0, 2, 11, 12), the owner measured input gradients of 0.775941 tiled and 1.115677 native with identity contribution 0.729280. The independent fixed-divisor calculation gave 0.502654. Even the native baseline differs from the computed value. The next control differentiates the average pool outside the engine with two storage layouts. A discrepancy there isolates an untiled pooling issue. Agreement directs investigation to the full residual and tile replay. The maximum absolute error is far above the original limits.

The [focused CUDA comparisons](../../MANUAL_CHECKS.md#specialized-layers-on-cuda) cover the outstanding gradients. Pytest cache warnings concern the result directory.

### CUDA gradient controls at T40S

Stephan confirmed [68b139d](https://github.com/DIAGNijmegen/lightstream/tree/68b139d384ee6d2a75cc4f9d4c63945ee68c6c8d) on Slurm with PyTorch `2.13.0a0+9186a08b2c.nv26.07` and CUDA 13.3. All three cases failed.

- Pooling backward outside the engine disagreed with the padded-window sum for every channels-last input element in FP32 and FP64. Contiguous NCHW matched in both precisions. Both FP64 grids passed output and scale comparisons and failed 912 of 912 input entries with the same maximum absolute error of 0.50283 as the isolated channels-last control. T40T uses contiguous storage only inside the stand-in pool. The original FP32 parity check now also requires each input gradient to match the explicit derivative.
- The full pointwise upstream differed from the direct FP64 product by at most 8.18e-8. Replay differed by 5.84e-4. Native normalization with replay upstream reproduced the streamed scale gradient. Scale, bias and input failed against the full image. Both TF32 flags were enabled. The flags permit reduced precision and do not identify the selected kernel. T40T requests IEEE FP32 on both paths to test this explanation.

Stephan reported three passes for the [T40T correction](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8126259859). The supplied node results omit the revision. The wider layer selection and optional backends remain unverified.

### Sampled convolution replay

[Stephan’s CUDA selection](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8126555977) returned 18 passes, two failures and 13 deselections. The excerpt omits the revision. Both 14 × 18 and 26 × 30 reached backward on a warm plan and stopped with the diagnostic convolution cursor at x = 7 and the next valid region at x = 8. The 10 × 10 control passed. Import deprecations and pytest cache permissions are separate from the assertion.

The external operator samples every second pixel. A seven-column dependency region can supply four samples, so advancing eight input columns need not omit a sample. The correction handles the gap only in the convolution diagnostic. Actual output ownership and input accumulation keep their existing rules. The [three-grid rerun](../../MANUAL_CHECKS.md#public-contracts-on-cuda) must complete the native FP64 comparisons. The revised public selection remains owner-run and unverified.

[Stephan’s browser receipt](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8123293094) confirms both operand definitions rendered on the earlier revision. It leaves the separate strict build exit status open.

### Inventory and pending checks

The [historical inventory](test-inventory.md) contains 267 definitions from 37 files. The historical T41 reconciliation recorded 241 retained, 21 replaced, one combined rollback definition and four retirements specific to the removed measurement code. At that checkpoint 263 rows selected 262 distinct definitions before parametrization; consult the current [coverage map](../../tests/coverage-map.md) for subsequent dispositions. The [T41 inventory receipt](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8121093621) at `8a854155` records static reconciliation.

The [T46 review](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8121361529) at `feff8048` counted 28 pages, 206 local references and 87 distinct API directives by static inspection.

From the repository root in the prepared environment, confirm the SHA against the [integration checkpoint](../../MANUAL_CHECKS.md#integration-checkpoint). The focused selection expects 11 passes and four CUDA deselections by static source count: two planning cases, one shifted attention crop, and eight selected example diagnostics, including three reducer dtype parameters.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_live_planning_data.py::test_bind_image_preserves_head_order_and_snaps_each_axis tests/engine/test_live_planning_data.py::test_output_sizes_use_the_actual_stride_provider tests/layers/test_streamingneighborhoodattention.py::test_dilated_fixture_residue_envelope_and_shifted_final_crop tests/test_gradient_comparison_examples.py
```

The historical T41 static default estimate was 492 including eight opt-in symbolic Gloo cases. T46R adds one data-only reference control, and T40U adds a convolution cursor check for 495 cases. T40W adds two indexed-buffer checks for a projected 497. T40X adds a symbolic geometry inspection case for 498. T40Z adds one synthetic overlap control for 499. T41A adds one comparison-plan control for 500. G01 adds 22 rule and minimum controls for a projected 522. G02 adds seven provider controls for 529. G04 adds two sizing declarations for 531. G03 adds five legacy square controls and four public analysis cases for 540. G05 added six metadata comparisons for a historical projected 546 with eight gated. These pre-E11 projections are not current collection counts. Those historical counts came from source, not a current collection. The [two-rank instructions](../../MANUAL_CHECKS.md#two-rank-preparation-on-data-only) separate symbolic coordination from actual prediction on two GPUs.

```sh
python -m pytest -ra -m cpu_safe tests/test_documentation_references.py
python -m mkdocs build --strict --site-dir ../lightstream-check-site
```

Stephan's [T46 strict build receipt](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8121620498) records **failure** at `feff8048` with Python 3.11.9, mkdocstrings 0.24.0, Python handler 1.7.4 and Griffe 0.38.0. The handler failed to collect `lightstream.core.analytical_geometry.operators.base.Operand`. [T46R #483](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8121755484) added explicit package markers for the operator parent and its spatial family.

Stephan's [isolated strict retry](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8122191027) at [3c3686ddf5](https://github.com/DIAGNijmegen/lightstream/tree/3c3686ddf5b4300b33b562ea1f643b91a475fac5) passed `pip check`. Mkdocstrings 1.0.8 with Python handler 2.0.12 stopped in configuration. The handler rejected `allow_inspection` as a top-level argument before reading `lightstream.core.analytical_geometry.operators.base.Operand`. The Material end-of-life banner was informational. The site sources and configuration were identical through #484 at `04009ae2db`.

The T46C change for [#430](https://github.com/DIAGNijmegen/lightstream/issues/430) retains the checkout root under `paths` and places `allow_inspection: false` in the Python handler’s `options`. The [existing environment](../../MANUAL_CHECKS.md#reuse-the-isolated-powershell-environment) is sufficient for the retry. Expect the guard to pass once, a clean strict build and both operand classes rendered. The focused case and site rebuild remain owner-run and unverified.

The separate `pip check` failure concerns Poetry 1.5.1 requiring `build>=0.10.0,<0.11.0` alongside installed `build==1.2.2.post1`. Record that environment result separately from API discovery. Use the isolated section 5 docs environment and verify dependency resolution before retrying. Packaging, rendered navigation, equations, generated signatures and browser behavior beyond the owner’s preview remain unverified.

For the [strict site and three data examples](../../MANUAL_CHECKS.md#strict-site-and-data-examples), follow section 5 for dependencies and copy the single block from each page into the specified sibling file. Check a fresh site index and a clean build exit. All three scripts are pending. These are the only CPU examples in this report.

| Source | Owner command from the root | Expected result |
| --- | --- | --- |
| [Geometry](../../docs/api/geometry.md) | `python ../check_geometry.py` | Private sine registration resolves and fresh defaults stay isolated. |
| [Layer API](../../docs/api/layers.md) | `python ../check_layers.py` | The last tile begins at (48, 48) and its snapshot survives mutation of the original box. |
| [Data loading](../../docs/tutorials/dataloading.md) | `python ../check_loader.py` | Finite normalized data and byte counts `16683 66732`. |

## What landed

The [design tree](plan.md) describes responsibilities. The links below follow the installed source at the reviewed revision. The public route resolves the graph symbolically, validates a reusable plan and installs specialized layers. Runtime image dimensions bind later. The same plan can serve different image sizes within its contract.

### Geometry and preparation

[Analytical geometry](../../lightstream/core/analytical_geometry/) owns the provider mathematics and bound plans; counts from T46 precede E11.

| Responsibility | Integrated files and reason for the split |
| --- | --- |
| Resolve operator calls | [registry.py](../../lightstream/core/registry.py) stores registrations. [defaults.py](../../lightstream/core/defaults.py) assembles independent defaults and production layer associations. `tracer.py` resolves FX calls and leaf decisions. `binding.py` translates metadata-only arguments to call records. The active analysis binds each invocation. |
| Evaluate domains | `forward.py` propagates call grids. `backward.py` maps dependencies. `alignment.py` reconciles all payload periods. `model_geometry.py` snapshots static data. Providers resolve live sizes from bound metadata. `errors.py` supplies failure diagnostics. |
| Reuse geometry | `cache.py` encodes and validates the analytical record. `cache_fingerprint.py` identifies configuration and providers independently of the schema. Provider rules supply current spatial arithmetic. |
| Local operators | `operators/base.py` defines the contracts. `operators/pointwise/{common,normalization}.py` cover pointwise rules. `operators/spatial/{window,convolution,pooling,interpolation,attention}.py` separate common support mathematics from operator assumptions. `operators/structural/geometry.py` combines merge and layout rules in one file. |
| Public installation | [streaming.py](../../lightstream/streaming.py) accepts a factory or model. [_streaming_setup.py](../../lightstream/_streaming_setup.py) coordinates preparation across ranks. [_tile_cache_store.py](../../lightstream/_tile_cache_store.py) handles persistence. Analytical grid data travels separately from live module references. |

The old measurement route, statistics probe, measurement hooks, engine tile-cache implementation, conversion dispatch table and engine mixins have been removed. Shared boxes, border widths and tile counts live in [core geometry](../../lightstream/core/geometry.py). [Output helpers](../../lightstream/core/outputs.py) own public flattening, paths and reconstruction. A graph with unsupported dependencies fails at its call site. A supported external target can supply a private rule.

### Engine and replay

[The engine package](../../lightstream/core/engine/) has **ten implementation modules plus `__init__.py`**, eleven Python files in all. The initializer resolves the public class lazily.

| Implementation | Responsibility |
| --- | --- |
| [assembly.py](../../lightstream/core/engine/assembly.py) | Place dense outputs, align masks and claim each owned position once. |
| [batch_norm.py](../../lightstream/core/engine/batch_norm.py) | Pin fixed BatchNorm statistics and affine flags, validate state and restore prior flags. |
| [lifecycle.py](../../lightstream/core/engine/lifecycle.py) | Bind callbacks once and snapshot immutable tile coordinates. |
| [planning.py](../../lightstream/core/engine/planning.py) | Bind full-image head sizes, origin alignment and safe input steps. |
| [preparation.py](../../lightstream/core/engine/preparation.py) | Install specialized layers, unwind partial changes and restore model identity. |
| [saliency.py](../../lightstream/core/engine/saliency.py) | Accumulate overlapping input gradients and optional assembly diagnostics. |
| [state.py](../../lightstream/core/engine/state.py) | Retain one image's traversal, replay references and cleanup state. |
| [streaming_engine.py](../../lightstream/core/engine/streaming_engine.py) | Orchestrate the public module, preparation, cache access and both passes. |
| [tiled_backward.py](../../lightstream/core/engine/tiled_backward.py) | Replay recorded origins, route head gradients and accumulate shared contributions. |
| [tiled_forward.py](../../lightstream/core/engine/tiled_forward.py) | Run ordered tiles, assemble spatial results and finalize terminal reductions. |

The [reducer adapter](../../lightstream/core/reducers/adapter.py) keeps additive statistics and replay state separate from [reducer formulas](../../lightstream/core/reducers/). A terminal reducer can consume several internal payloads in positional order and expose one public tensor. Assembly applies spatial ownership and the user mask. Replay still adds all valid contributions through shared features and input halos. The [lifecycle diagram](../../docs/architecture/index.md) follows delayed backward and cleanup.

## Callable contracts and migration

The [public preparation route](../../docs/modules/preparation.md) takes a module or zero-argument factory. The arguments after the first are keyword-only. The prepared object implements the following calls. The first boolean after `image` controls output placement.

```python
prepare_streaming(model_or_factory: nn.Module | Callable[[], nn.Module], *,
    tile_size: int | tuple[int, int], tile_cache_path: str | Path | None = None,
    tile_cache: dict | None = None, registry=None, **constructor_options) -> StreamingEngine

get_tile_cache()
load_tile_cache(state)
release_slide_state()
forward(image, result_on_cpu=False, mask=None, validate_input_alignment=False)
backward(image, grad, mask=None)
```

[Constructor options](../../docs/modules/constructor.md) reach `StreamingConstructor(model, tile_size, …, *, registry=None)` through the public helper. The constructor retains `prepare_streaming_model()`, `create_streaming_model()` and `save_parameters()`. The [engine](../../docs/modules/scnn.md) also supports direct construction with `StreamingEngine(stream_module, tile_shape, …, *, registry=None)`. The direct shape is a positive NCHW tuple and may be rectangular. The public helper accepts a square side or a (height, width) tuple in pixels. See [constructor.py](../../lightstream/core/constructor.py) and [streaming_engine.py](../../lightstream/core/engine/streaming_engine.py) for all defaults, including their different transfer and normalization defaults.

- Pass one cache source, either `tile_cache_path` or `tile_cache`. On an ordinary miss or incompatible entry, regenerate analytically. With `cache_only=True`, invalid or absent geometry must fail. A compatible hit skips the initialization callback pair. Cold setup runs the before callbacks, restores preparation-entry model state and runs the after callbacks before final installation. An opaque leaf still needs a provider. `add_keep_modules` only controls tracing.
- Use `get_tile_cache()` for analytical data. Engine reload requires the installed plan to match. Keep model parameters in model checkpoints. Migrate measured artifacts by preparing once in ordinary mode and exporting the new cache. Remove the old measurement tolerance `eps`, the probe import and legacy comparison flags. The comparison CLI accepts `analytical-vs-untiled`. Historical measured comparisons belong on the historical revision.
- Preserve the image, mask and output structure for replay. A successful delayed backward consumes its forward state. Use `release_slide_state()` to discard pending work. Finish or release the slide before `disable()` restores the reference modules. `enable()` installs the prepared bindings again. Keep one outstanding replay per engine.
- The [public import table](../../docs/api/index.md#import-compatibility) preserves lazy `prepare_streaming`, `analyze_geometry`, `LightningStreamingModule` and `StreamingClassifier`. Use `lightstream.core.engine.StreamingEngine` and `lightstream.core.layers`; `core.scnn`, its `StreamingCNN` alias, historical `layers/streaming*.py` shims and redundant attention aliases were deliberately removed. Old whole-model pickles referencing them may fail: export a native state dictionary with the old version, recreate the model, load weights and prepare again. See [reducer migration](../../docs/modules/reducers.md#migration-and-checkpoints).
- `LightningStreamingModule(*, engine_factory)` builds the engine during setup. Use `forward(x, mask=None)` and `backward_streaming(image, grad, mask=None)` on the adapter. The [model API](../../docs/api/models.md) describes family factories. Models with stochastic training, spatially global operations, data-dependent control flow or unregistered leaves require an explicit design decision before tiling.

[Migration examples](../../docs/modules/constructor.md#migrating-old-setup-calls) also cover the former identity conversion helpers, keep-list behavior and storage API. The public route now uses FX preparation. Use `analyze_geometry` and `engine.inspect_image(shape)` for current inspection; retired experimental geometry helpers are not the installable cache API.

### Private registration and geometry

Use a fresh `production_registry()` when preparing specialized layers. `default_registry()` supplies the underlying operator rules. `copy()` separates the mappings and shares provider objects, so providers must keep analysis state local to each invocation. The [registration surface](../../lightstream/core/registry.py) accepts these calls.

```python
register_module(target, geometry=None, *, leaf=False, include_subclasses=False, module_configuration=None, replace=False)
register_modules(*targets, geometry, leaf=False, include_subclasses=False, module_configuration=None, replace=False)
register_function(target, geometry=None, *, replace=False)
register_functions(*targets, geometry, replace=False)
register_method(target, geometry=None, *, replace=False)
register_methods(*targets, geometry, replace=False)
register_streaming_layer(layer=None, geometry=None, *, leaf=False,
    include_subclasses=False, module_configuration=None, replace=False)
```

Exact targets take precedence. Function objects and method names occupy separate tables. Opt in to subclass resolution for a module and replace an existing target explicitly. A singular operator decorator constructs a zero-argument provider. An opaque leaf requires a complete local rule. Unregistered composites can expand into supported calls. The tracer resolves each invocation separately, including repeated uses of one module.

The [operator contract](../../lightstream/core/analytical_geometry/operators/base.py) uses these methods on a `GeometryOperator`.

```python
forward(context: OperatorContext) -> ForwardGeometry
backward(context: OperatorContext, forward: ForwardGeometry, output_lost: Lost) -> BackwardGeometry
output_size(input_sizes: tuple[tuple[int, int], ...], metadata: Any) -> tuple[int, int]
```

The context identifies the invocation, constants and spatial operands. `ForwardGeometry` carries a grid, size metadata and input alignment. Borders count cells on the corresponding grid. Reverse propagation returns an `OperandDependency` for each spatial binding. The default unary size rule preserves height and width. A size-changing provider supplies its own formula for arbitrary valid image sizes. Give external providers a version and stable `cache_fingerprint()` data. External model leaves also need data-only fingerprints of geometry-affecting configuration.

[Specialized layers](../../lightstream/core/layers/base.py) declare `reference_type`, `from_reference(module, geometry)` and `to_reference()`. Preserve parameter identity, buffers, aliases, device, dtype and optimizer state. Optional callback pairs are `begin_image(plan)` and `end_image(plan)`, `begin_pass(plan, phase)` and `end_pass(plan, phase)`, and `begin_tile(context)` and `end_tile(context)`. The tile context snapshots input coordinates for delayed replay. An [additive reducer](../../lightstream/core/reducers/base.py) implements `compute_tile_statistics(*inputs, valid_mask=None)` and `compute_image_result(*statistics)` and exposes `forward(*inputs, mask=None)`.

### External example without package edits

The [complete private extension](../../docs/developer_guide/extensions.md) defines a sine call, a channel rule, an even-position sampler, a tile-aware replacement and a masked mean square outside Lightstream. Its first registration is sufficient to support a graph that applies sine at each location. This excerpt shows the isolation check within that recipe.

```python
import torch
from lightstream.core.defaults import production_registry
from lightstream.core.analytical_geometry.operators.pointwise.common import PointwiseGeometry

registry = production_registry()
registry.register_function(torch.sin, geometry=PointwiseGeometry())
assert registry.resolve_function(torch.sin).geometry is not None
assert production_registry().resolve_function(torch.sin) is None
```

Pass that same registry to `prepare_streaming`. The guide's full CUDA example evaluates a 38 × 46 input with 16-pixel tiles. The sampled grid is 19 × 23. Removing one row leaves 414 positions. Test the public (1, 3, 1, 1) result, input gradient and every named parameter gradient against a separate native copy. Strict warm preparation must reuse the matching plan and reject the revised provider. Disabling restores the original layer. [Private extension tests](../../tests/integration/test_private_extensions.py) add distinct image sizes and rollback controls. These expectations come from source and await CUDA verification.

## CUDA owner selections and limitations

All results in this section are pending on the integrated revision. Stephan first follows [CUDA preflight](../../MANUAL_CHECKS.md#3-cuda-engine-check) in the installed environment from the repository root. Stop on a missing device, missing backend, unsupported graph or allocation error. Record deselections and skips separately. The shared [gradient parser](../../examples/gradient_comparison.py) defaults to `auto`, which can select CPU. Use the explicit device in every comparison.

```sh
python -c "import torch, sys; print(torch.__version__, torch.version.cuda); sys.exit('STOP: CUDA unavailable') if not torch.cuda.is_available() else print(torch.cuda.get_device_name(0))"
python -m pytest -ra -v -m cuda tests/integration/test_private_extensions.py
python -m pytest -ra -m cuda --maxfail=3 tests/equivalence/test_tile_matrix.py
```

The first pytest command targets three external-graph replay cases and two installation rollback cases. The [FP64 matrix](../../tests/equivalence/test_tile_matrix.py) has 24 items and 30 tile comparisons across root convolution, residual and masked mean fixtures. The [comparison helper](../../tests/helpers/equivalence.py) holds weights, image, mask and output gradients fixed. It checks structure, dtype, finite values, input gradients and named parameter gradients at `atol=1e-11`, `rtol=1e-9`. Check the first excessive error against its local allowance. A seam shift, missing gradient or displaced contribution requires investigation even if a global sum agrees. Follow [bounded diagnosis](../../tests/README.md#fp64-verification) with the original seed and precision.

### Gradient, timing and memory examples

Stephan can run these examples individually after preflight on an appropriately sized CUDA host. Record the SHA, software, device, model mode, seed, image dimensions, tile width and cache mode for each result.

```sh
python -m examples.tiling.compare_analytical_cnn --device cuda --tile-size 128 --image-height 368 --image-width 368 --strict
python -m examples.tiling.compare_analytical_resnet --arch 18 --device cuda --strict
python examples/compare_grad_gem.py --device cuda --dtype float64 --tile-size 32 --input-size 320 --verbose
```

- The [tiling commands](../../examples/tiling/README.md) compare independent untiled and tiled FP64 runs. Check grid dimensions, minimum tile, alignment, actual starts, shifted seams and replay count. On the CNN, expect the single convolution and the small network to report agreement. The CLI uses `atol=1e-11` and `rtol=1e-10`. Keep the script's own thresholds. On ResNet inspect layer4 with frozen batch normalization. Use `--trace-weight auto` on a separate diagnostic run if that convolution is implicated.

[Stephan’s CUDA report](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8130014294) ended after the single convolution’s tiled forward pass while constructing the diagnostic window. The traceback omitted the SHA. No backward or numerical comparison was reported. ResNet18 started, and the excerpt gave no GeM result. T41A uses current output assembly for spatial crops and the planning helper for verbose gradient origins. The [shifted CNN check](../../MANUAL_CHECKS.md#comparison-examples-and-shifted-saliency-on-cuda), ResNet18 and verbose GeM remain owner-run and unverified.
- The [masked attention GeM comparison](../../examples/compare_grad_gem.py) prints tiled and independent outputs, loss diagnostics, named gradients and input saliency. Inspect missing gradients and the full numerical report even on a zero exit status. Forward and replay timers cover individual stages. CUDA peak allocated memory includes live tensors at the start of each interval. The [shared timing code](../../examples/gradient_comparison.py) synchronizes and resets the peak counter. Measure setup separately with a fresh cache and again with compatible geometry. Record wall time to a ready engine, tile counts and origins, forward and replay times, peak allocated MiB and processed image pixels per second. Repeat under the same seed, input, dtype, device and backend on a compatible earlier checkout. No speed or memory claim follows from the historical smoke tests.
- [TestNet](../../lightstream/models/testnet/factories.py) classification now has `nn.Tanh` registered by default. The current example and the [saliency fixture](../../tests/models/test_saliency.py) remain owner-run and unverified on this tree. [Stephan’s rerun](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8128928530) at `6631071` passed native FP64 raw gradients, exact support, the four-pixel crop, all shifted write windows, exact cropped parity and the historical 24-column gap. It stopped at the final ownership assertion because every reference-supported position still had a value. The log gives no ownership error magnitude. T40Z checks lost writes against the independent untiled gradient. The controlled overlap and [high-memory CUDA comparison](../../MANUAL_CHECKS.md#comparison-examples-and-shifted-saliency-on-cuda) are unverified.
- Neighborhood attention requires compatible backend geometry, dtype and memory. Keep the existing FP32 NATTEN discrepancy deferred. The optional [real-backend checks](../../MANUAL_CHECKS.md#4-real-natten-on-cuda), BF16, compiled execution, full-family model runs, delayed multi-image scenarios, Lightning prediction and distributed device checks each require their own owner evidence. No optional backend was exercised for this report.

## Handoff

At the T48 handoff, the [tracker](https://github.com/DIAGNijmegen/lightstream/issues/373) collected commands, revisions, environments, counts, skip reasons and failure details. [T48](https://github.com/DIAGNijmegen/lightstream/issues/431) records the review. The [E12 supplement](#e12-evidence-supplement) and [owner decision](#final-owner-decision) followed integration.

## E11 integration checkpoint

The audited source base is [e6d2236ee71ea1b769952d484fd2b6114ca24bac](https://github.com/DIAGNijmegen/lightstream/tree/e6d2236ee71ea1b769952d484fd2b6114ca24bac); the report itself follows it. [Sol's prerequisite receipt](https://github.com/DIAGNijmegen/lightstream/issues/525#issuecomment-8200067887) records the integrated chain and static reviews. Runtime evidence below is revision-specific, not a pass on this tree. T48 required independent report review and Sol approval. Stephan recorded the [final decision](#final-owner-decision).

| Change | Integrated PR and commit |
| --- | --- |
| C02 registration and cache identity | [#535](https://github.com/DIAGNijmegen/lightstream/pull/535), [febaeb6](https://github.com/DIAGNijmegen/lightstream/commit/febaeb6) |
| C01 grouped reducer planning | [#536](https://github.com/DIAGNijmegen/lightstream/pull/536), [fcac8bd](https://github.com/DIAGNijmegen/lightstream/commit/fcac8bd) |
| C03 BatchNorm | [#537](https://github.com/DIAGNijmegen/lightstream/pull/537), [5c58fee](https://github.com/DIAGNijmegen/lightstream/commit/5c58fee) |
| C04 channel normalization and hooks | [#538](https://github.com/DIAGNijmegen/lightstream/pull/538), [7b229bd](https://github.com/DIAGNijmegen/lightstream/commit/7b229bd) |
| C05 exact square sizing | [#539](https://github.com/DIAGNijmegen/lightstream/pull/539), [179935f](https://github.com/DIAGNijmegen/lightstream/commit/179935f) |
| C06 native merges | [#540](https://github.com/DIAGNijmegen/lightstream/pull/540), [89d05b9](https://github.com/DIAGNijmegen/lightstream/commit/89d05b9) |
| C07 preparation and inspection | [#541](https://github.com/DIAGNijmegen/lightstream/pull/541), [84ab13b](https://github.com/DIAGNijmegen/lightstream/commit/84ab13b) |
| C08 examples and factories | [#542](https://github.com/DIAGNijmegen/lightstream/pull/542), [0615d4a](https://github.com/DIAGNijmegen/lightstream/commit/0615d4a) |
| C09 import migration | [#543](https://github.com/DIAGNijmegen/lightstream/pull/543), [e6d2236](https://github.com/DIAGNijmegen/lightstream/commit/e6d2236ee71ea1b769952d484fd2b6114ca24bac) |
| T40 attention route diagnostics | [#524](https://github.com/DIAGNijmegen/lightstream/pull/524), [e8aa09b](https://github.com/DIAGNijmegen/lightstream/commit/e8aa09b); [disposition](https://github.com/DIAGNijmegen/lightstream/issues/431#issuecomment-8198152297) |
| T46 strict docs correction | [#483](https://github.com/DIAGNijmegen/lightstream/pull/483), [3c3686d](https://github.com/DIAGNijmegen/lightstream/commit/3c3686ddf5b4300b33b562ea1f643b91a475fac5); build outcome above remains historical |

**Static contract audit.** `analyze_geometry(model).minimum_square_tile_size` derives the exact square bound without a trial tile: round the larger independent axis minimum up to the LCM of the *extent* multiples. Origin alignment is a separate constraint; do not round the square to origin alignment merely because tile starts must align. Unsupported custom constraints need a provable minimum or reject. Rectangular `minimum_tile_size`, `tile_multiple`, `required_input_alignment` and `for_tile()` remain distinct. Grouped reducer payloads use the intersection of valid crops for forward safe steps, while replay propagates the union of downstream dependencies; separate heads remain separate. Native add and multiply, constants, channel broadcasts and repeated inputs replace the retired merge wrapper. Specialized autograd paths remain in place; static inspection does not establish numerical equivalence.

BatchNorm requires tracked running statistics before analysis and cache fingerprinting; preparation freezes statistics and affine parameters, preserves input gradients and parameter identity, guards later conflicts and restores prior flags on disable or failure. Compare against an identically frozen native copy. Channel-only LayerNorm and LayerScale retain their specialized gradients and shared child hooks; spatial normalization is rejected. C07 reuses validated results within a transaction while still tracing and validating cache hits; changed callback bindings must revalidate. `engine.inspect_image(shape)` returns an `ImageInspection` with head windows, output sizes and nominal step. Iterate its `plan` (`ImageTilePlan`) for input origins and boundary flags; windows precede ownership and masking. For exact pending forward replay starts, use `engine.replay_origins`; standalone backward may differ. These data-only views retain no image tensors and add no model traversal. Measure preparation and replay separately; there is no verified performance result on this tree.

Registration supplies tracing, geometry, versioned cache identity and optional specialized conversion together. Direct registration and instance decorators are supported; provider configuration must be stable data or explicitly geometry-independent. `Tanh` is registered. Current signatures above include `module_configuration`. A cache is analytical geometry, not model weights; ordinary incompatible entries regenerate, strict cache-only rejects them. See the [complete private provider recipe](../../docs/developer_guide/extensions.md), including direct and decorator forms, size-changing provider, stable fingerprint and specialized layer. Its CUDA output and gradient checks are **runtime unverified**. Earlier historical inspection and migration descriptions above are limited by the E11 contract and current API documentation.

The [test map](../../tests/coverage-map.md), [owner guide](../../MANUAL_CHECKS.md) and [original inventory](test-inventory.md) document dispositions. The older 267-definition baseline and pre-E11 projections do not establish current collection totals. The [15 owner metadata passes](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8133231643) apply to `c2588c4` only. The earlier CPU and authenticated historical listener receipts above retain their actual skips and deselections. No fresh listener was authorized. Strict documentation at this base, package builds, CI, current CPU-safe selections, GPU parity, optional backends and throughput/memory are **runtime unverified — owner-run**. The two recorded strict build failures and browser-only preview above are not a successful strict build. Owner command: `python -m mkdocs build --strict --site-dir ../lightstream-check-site`; inspect generated signatures, navigation, equations and example links separately.

### Manual example results matrix

The complete commands, default dimensions and prerequisites are pinned in the actual [C08 matrix at 0615d4a](https://github.com/DIAGNijmegen/lightstream/blob/0615d4a/examples/tiling/README.md#owner-command-matrix), also present in the [integrated matrix](../../examples/tiling/README.md#owner-command-matrix). Each command below runs from the repository root after [CUDA preflight](../../MANUAL_CHECKS.md#3-cuda-engine-check). Model execution is Stephan's alone. `--strict` tiling runs compare independent native and tiled output, input and named trainable parameter gradients at the existing FP64 tolerances; shape, dtype, finite values and missing gradients matter. Most gradient scripts report raw absolute differences without a general parameter tolerance verdict; inspect every named result and distinguish intentionally disconnected parameters from one-sided missing gradients. With verbose or saliency diagnostics, the shared production saliency check applies its `--input-grad-rtol` and `--input-grad-atol` bounds (defaults 1e-4 and 1e-6); assembly diagnostics can fail on coverage or values. NAT is a separate strict comparison with dtype-specific bounds for output, input gradient, named gradients and SGD updates; a failed check exits nonzero. Record SHA, device, software, dtype, dimensions, tile, seed, cache and actual skips. No per-case Stephan acceptance is recorded below unless explicitly linked.

| Entry and owner command | Device / dtype / prerequisites and cases | Result and verdict |
| --- | --- | --- |
| `python -m examples.tiling.compare_analytical_cnn --device cuda --tile-size 128 --image-height 130 --image-width 142 --strict --verbose` | CUDA FP64; single convolution and small CNN; near-tile shifted rectangle. Also matrix 256×320 at tile 128 and 194×250 at tile 96. | [Earlier 368² report](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8130014294) stopped after tiled forward in diagnostic reporting; SHA omitted, no numerical comparison. Corrected path unverified, no verdict. |
| `python -m examples.tiling.compare_analytical_resnet --device cuda --strict --trace-weight auto` | CUDA FP64, torchvision; ResNet18 layer4, frozen BN, default 2560 tile / 3200² image. | Started in same earlier report; no parity result or verdict. |
| `python -m examples.tiling.compare_analytical_convnext --device cuda --strict --trace-weight auto` | CUDA FP64, timm atto; tile 3200, image 3200×3328; channel normalization and scales. | Runtime unverified; no verdict. |
| `python -m examples.tiling.compare_analytical_nat --device cuda --dtype float64 --attention-backend natten --strict` | CUDA FP64, compatible NATTEN and timm; pico, tile 2560 / 4800², may exceed memory. | Backend and dtype support unverified; five separate real-backend failures below remain open. No example verdict. |
| `python -m examples.tiling.compare_analytical_segment --device cuda --outputs maps --strict` | CUDA FP64, torchvision; four dense maps; tile 768 / 1440×1520, frozen BN. Also run `--outputs reduced --mask --strict` for masked pooled heads. | Runtime unverified; no verdict. |
| `python -m examples.tiling.compare_analytical_sshr --device cuda --outputs maps --strict` | CUDA FP64, torchvision; four stride branches and fused map, tile 3072 / 4608², frozen BN. Also `--outputs reduced --mask --strict` for masked means. | Runtime unverified; no verdict. |
| `python examples/compare_grad_testnet.py --device cuda --dtype float64 --verbose` | CUDA FP64; TestNet output, saliency and named gradients; intentionally disconnected attention-gate parameters identified. | Current script unverified; separate historical saliency fixture result above is not a script verdict. |
| `python examples/compare_grad_resnet.py --device cuda --dtype float64 --verbose` | CUDA FP64, torchvision; output, input and named gradients. | Runtime unverified; no verdict. |
| `python examples/compare_grad_convnext.py --device cuda --dtype float64 --no-pretrained --verbose` | CUDA FP64, timm; random weights and named gradients. | Runtime unverified; no verdict. |
| `python examples/compare_grad_segment.py --device cuda --dtype float64 --verbose` | CUDA FP64, torchvision; dense/reduced outputs and trainable gradients. | Runtime unverified; no verdict. |
| `python examples/compare_grad_sshr.py --device cuda --dtype float64 --diagnose-saliency-assembly --verbose` | CUDA FP64, torchvision; named gradients and overlap assembly checks at configured tolerances. | Runtime unverified; no verdict. |
| `python examples/compare_grad_gem.py --device cuda --dtype float64 --verbose` | CUDA FP64; masked attention GeM, output, loss, saliency and named gradients. | Earlier CNN report included no GeM result; no verdict. |
| `python examples/compare_grad_natformer.py --device cuda --dtype float32 --variant nat_pico --weights random --attention-backend natten --verbose` | CUDA FP32, compatible NATTEN and timm; checks output, input and named gradients including relative-position bias, plus SGD updates. Defaults (rtol, atol): output (2e-4, 2e-5), input (5e-4, 5e-5), parameters (1e-3, 1e-5), updates (1e-3, 1e-7); nonzero on mismatch. FP64 and explicit overrides have separate bounds in the script. | Runtime unverified; no verdict. |
| `bash examples/tiling/memory_resnet18.sh` | Linux `/proc/self/status` and writable `/proc/self/clear_refs`; randomly initialized FP64 ResNet18 analysis, no model forward. | Runtime and peak RSS unverified; OS-dependent, no performance verdict. |
| `python examples/camelyon.py --image-dir /path/to/packed-slides --label-csv examples/reference.csv --device cuda` | CUDA, training default precision; Lightning, pandas, pyvips, native libvips, pretrained weights available, all licensed TIFFs including page 4 and populated test split. | Training startup and outcome unverified; no parity claim or verdict. |

For all examples retain first mismatch and tile origin, loss and gradient details, missing values and exit status; a forward timer or successful process alone does not establish parity. Compare performance only on matched configurations and report cache preparation, tile counts, forward, replay and peak memory separately. No speed claim follows from historical timings.

### Outstanding failure routing

The [T40 disposition](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8198028881) preserves five real NATTEN parity failures with both TF32 controls off: one dilated layer and four two-layer cases. Their exact owner logs and revision must be reconciled before attributing a cause. [#524](https://github.com/DIAGNijmegen/lightstream/pull/524) adds route diagnostics, not a fix. On the owner's compatible CUDA host, after the strict smoke, use [the known-index control and on/off route procedure](../../MANUAL_CHECKS.md#investigate-the-five-attention-parity-failures); compare full-frame and tiled FP64 outputs, inputs and named gradients, recording unavailable routes separately. Route backend or precision differences to attention; geometry phase or sizing to geometry; seam ownership and replay to engine; stale identity to preparation; extension failures to registry/provider; documentation build or import failures to docs/migration. Rerun the same narrow case after a correction and retain both receipts. Original thresholds and assertions remain intact.

## E12 evidence supplement

30 December 2026

This supplement audits the integrated source at [ef0cad6](https://github.com/DIAGNijmegen/lightstream/commit/ef0cad6), after F01–F07. It does not replace the closed T48 receipt at `bf31bcb` or turn earlier results into results for this revision. The PR conversation links below contain the final Sol approval; F01 and F03–F05 also have the required independent Terra verdict. F02, F06 and F07 received Sol review. F08 required independent review and Sol approval on its final SHA.

| Change | Integrated commit and review conversation | Static disposition |
| --- | --- | --- |
| F01 | [74c6096](https://github.com/DIAGNijmegen/lightstream/commit/74c6096), [#555](https://github.com/DIAGNijmegen/lightstream/pull/555) | Registry leaf configuration replaces keep overrides; fresh and strict cache identity and fixed BatchNorm remain required. |
| F02 | [a766aa6](https://github.com/DIAGNijmegen/lightstream/commit/a766aa6), [#557](https://github.com/DIAGNijmegen/lightstream/pull/557) | Five public factory preparation cases and fifteen example routes are documented; preparation tests do not establish numerical parity. |
| F03 | [4ca4b96](https://github.com/DIAGNijmegen/lightstream/commit/4ca4b96), [#558](https://github.com/DIAGNijmegen/lightstream/pull/558) | Specialized layers use `from_reference` / `to_reference`; identity, alias and rollback controls accompany conversion. |
| F04 | [7748c0e](https://github.com/DIAGNijmegen/lightstream/commit/7748c0e), [#554](https://github.com/DIAGNijmegen/lightstream/pull/554) | Active input saliency accumulation and capture replace the direct legacy hook. |
| F05 | [566d213](https://github.com/DIAGNijmegen/lightstream/commit/566d213), [#556](https://github.com/DIAGNijmegen/lightstream/pull/556) | Disabled debug logging avoids traversal; trusted bindings are reused while external changes still require validation. No timing claim follows. |
| F06 | [90263fe](https://github.com/DIAGNijmegen/lightstream/commit/90263fe), [#559](https://github.com/DIAGNijmegen/lightstream/pull/559) | Diagnostic differences receive REVIEW; PASS requires satisfied explicit criteria. Failures and existing tolerances remain. |
| F07 | [ef0cad6](https://github.com/DIAGNijmegen/lightstream/commit/ef0cad6), [#560](https://github.com/DIAGNijmegen/lightstream/pull/560) | Current terminology, migration guidance and touched tests are updated; no broader architecture change is claimed. |

**Intentional migration and displaced checks.** `add_keep_modules`, `add_modules_to_keep()` and `_extra_leaves` are retired; register custom leaf boundaries with geometry and stable cache configuration. Preparation still freezes tracked BatchNorm statistics and affine parameters, preserves input gradients and restores prior flags on disable or failure; random example weights do not provide trained statistics. Legacy specialized conversion methods and the direct saliency hook are retired in favor of the reference interface and active capture. Earlier removals include `core.scnn`, `StreamingCNN`, old `layers/streaming*.py` shims and redundant aliases: old whole-model pickles can require export of a native state dictionary with the old version and reconstruction. See [migration guidance](../../docs/api/index.md#import-compatibility).

The [coverage map](../../tests/coverage-map.md) records F01's replacement of leaf mutation checks with registration/rejection and cache identity controls; F03's B085–B087, B089–B090, B093, B095, B107, B136–B137, B139–B140 and B153 conversion migrations; and F04's B054–B055 CUDA checks plus B056–B057 moved to `InputSaliency.add` and B058–B059 to `capture_input_gradient`. The retired hook's three-channel gate and direct return are not claims about the active path. F05 adds traversal, external validation and binding-count controls; F06 adds four synthetic verdict controls. Consult the map for destinations and the [owner guide](../../MANUAL_CHECKS.md) for current selectors, including CUDA and opt-in groups. No test was collected or run for this supplement.

### Example reconciliation and status

The [current owner command matrix](../../examples/tiling/README.md#owner-command-matrix), [preparation audit](../../examples/tiling/README.md#preparation-paths-audited-for-e12) and [manual guide](../../MANUAL_CHECKS.md#full-manual-example-inventory) are the command authority. The historical 15-row matrix above retains detailed commands, dimensions and prior reports; its results are not fresh runs. Current paths reconcile as follows. All are **runtime unverified at ef0cad6**, with no new owner numerical verdict:

| Route | Current fixture / preparation and owner command reference |
| --- | --- |
| Tiling CNN | Native CNN, direct preparation; [three CUDA FP64 CNN commands](../../examples/tiling/README.md#owner-command-matrix) cover 130×142 and 256×320 at tile 128, and 194×250 at tile 96. The guide additionally specifies 368²/tile 128 with expected starts 0, 126, 240. |
| Tiling ResNet | Native split ResNet18, direct preparation; CUDA FP64, frozen BN, `--strict --trace-weight auto`. |
| Tiling ConvNeXt | Native timm atto, direct preparation; CUDA FP64, `--strict --trace-weight auto`. |
| Tiling NAT | Native NCHW pico, direct preparation; CUDA FP64 NATTEN, `--strict`, compatible backend and timm required; memory and FP64 support unverified. |
| Tiling WSS / segment | Native spatial and reduced models; CUDA FP64, `--outputs maps --strict` and `--outputs reduced --mask --strict`. |
| Tiling SSHR | Native spatial and reduced models; CUDA FP64, the same maps and masked reduced selections. |
| Gradient TestNet | `streaming_testnet`, CUDA FP64 `--verbose`; stop-gradient attention-gate parameters are intentionally disconnected. |
| Gradient ResNet | Random `streaming_resnet50`, CUDA FP64 `--verbose`. |
| Gradient ConvNeXt | `streaming_convnext_atto`, CUDA FP64 `--no-pretrained --verbose`, avoiding a download. |
| Gradient WSS / segment | Random `streaming_wss`, CUDA FP64 `--verbose`; unused classifier parameters are identified. |
| Gradient SSHR | Random `streaming_sshr`, CUDA FP64 `--diagnose-saliency-assembly --verbose`; unused classifier parameters are identified and assembly has explicit checks. |
| Gradient GeM | Native tiny model, direct preparation; CUDA FP64 `--verbose`. |
| Gradient NAT | `streaming_nat_pico` and independent native reference; CUDA FP32 random weights, NATTEN and `--verbose`; output, input, named gradients and SGD updates have configured bounds. |
| Memory ResNet18 | Native random split model, `analyze_geometry` only; Linux `/proc` permissions, no model forward or engine installation. No measured RSS or performance verdict. |
| Camelyon | Lightning factory to `streaming_resnet18`; CUDA training, page-4 licensed TIFFs and populated test split, CSV, libvips/pyvips, Lightning, pandas and cached or downloadable pretrained weights. Startup is not a parity check. |

For exact commands, options and default dimensions follow the linked matrix. Compatible non-attention scripts expose `auto` and `cpu`, but these owner examples specify CUDA under the current execution policy; neighborhood attention requires CUDA and cannot fall back to CPU. The factory comparisons use random weights unless specified; real inference/training needs appropriate BatchNorm statistics. TestNet segmentation has no dedicated command in the matrix. Memory, backend or missing data can prevent a run and leave its coverage unverified.

**Interpretation.** Tiling `--strict` compares independent output, input and named trainable gradients with existing tolerances; shape, dtype, nonfinite values and missing required gradients matter. Shared gradient and GeM finite differences without general bounds are REVIEW, not numerical PASS; saliency and SSHR assembly checks have their own bounds. NAT checks configured output, input, parameter and SGD-update bounds; `--no-input-grad` skips input comparison and optional NHWC feature-map comparison excludes its classification head. PASS applies only to selected criteria; FAIL includes the affected name, observed error and threshold where applicable. A skipped case, unavailable backend, empty selection or diagnostic-only zero exit is not a pass. Stephan records SHA, device, software, dtype, dimensions, tile, seed, cache, exclusions and first discrepancy and judges the examples. Historical owner results and skips retain their original revision and scope above; no new run, collection, build or listener result is claimed here.

### Open NATTEN discrepancies

The [T40 owner disposition](https://github.com/DIAGNijmegen/lightstream/issues/425#issuecomment-8198028881) records five discrepancies with both TF32 controls off. These include one single-layer case with kernel size 3 and dilation 2 and four two-layer cases. The diagnostic source identifies the latter by `(kernel, second dilation)` as `(3, 1)`, `(7, 1)`, `(3, 2)` and `(7, 2)`; these four and the dilated single-layer discrepancy remain five separate findings. Reconcile the original owner logs and revision before attributing causes. [#524](https://github.com/DIAGNijmegen/lightstream/pull/524) adds diagnostics, not a correction.

Keep hypotheses distinct: layer math or relative-bias indexing; backend route or precision; numerical accumulation order; assembly/ownership and replay of contributions; and geometry phase, border or tile sizing. None is established by the reported failures. After the owner CUDA preflight and strict smoke, the [documented known-index control and route procedure](../../MANUAL_CHECKS.md#investigate-the-five-attention-parity-failures) compare on/off routes against FP64, recording outputs, input and named gradients, first mismatch and unavailable routes. A skipped control or matching references does not resolve the original findings. Retain original thresholds and receipts; no automatic rerun or performance claim is authorized.

At F08, the strict documentation and package builds, CI, factory checks, GPU parity, optional backends and examples still lacked current run evidence on the audited source base. The [owner guide](../../MANUAL_CHECKS.md#choosing-a-revision) and linked example matrix supply the commands and expected outcomes.

## Final owner decision

Stephan [approved T49](https://github.com/DIAGNijmegen/lightstream/issues/432#issuecomment-8295591908) at [`9fa8e72`](https://github.com/DIAGNijmegen/lightstream/commit/9fa8e72) after reviewing the manual checks. The [closing checkpoint](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8295592861) records integration of all twelve epics, including E12 and its [F08 supplement](https://github.com/DIAGNijmegen/lightstream/issues/553). The original [T48 evidence](https://github.com/DIAGNijmegen/lightstream/issues/431) remains tied to its source revisions.

Stephan deferred the [five NATTEN cases](#open-natten-discrepancies) to [#579](https://github.com/DIAGNijmegen/lightstream/issues/579) outside the milestone. Preserve the original assertions and tolerances. Sign-off included no new per-case counts. Skips and unverified checks retain their recorded status.
