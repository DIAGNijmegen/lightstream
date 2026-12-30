# Lightstream core refactoring specification

Approved specification for `refactor`, originally based on `e17d3c7`. The layout and snippets illustrate the design.

Lightstream should let a reader follow a model from PyTorch to streamed predictions and gradients. A contributor should be able to add an ordinary activation with one registration and verify it against PyTorch. The refactor must preserve the analytical mathematics, streaming behavior and performance of supported configurations.

## E12 corrections

[Post-T48 review, #545](issues/E12.md) supersedes conflicting examples and compatibility instructions below. The baseline is `bf31bcb`. Keep E11 behavior except for these explicit corrections. Findings from static review still need owner verification.

- **F01 and F02.** Retire `add_keep_modules`, `add_modules_to_keep()` and `_extra_leaves` throughout setup, constructors, factories, tests and guidance. The measured generator used to substitute identities. FX leaf selection belongs to the registry. Use `leaf=True` with appropriate geometry and cache configuration for custom boundaries. Preserve strict identity on fresh and cached preparation. Exercise real public factories without downloads or model forwards. Keep ReLU, Sigmoid and Tanh on the shared pointwise rule.
- **BatchNorm.** Stephan supplies suitable running statistics and a tile size, optionally setting eval and freezing himself. Streaming preparation still enforces fixed statistics and affine parameters, warns once on conflicting training requests and preserves gradients through inputs. No special tile calculation or changes to other normalization. Keep C03 guards and restoration. Simplify only where equivalent protection is demonstrated.
- **F03 and F04.** Use `from_reference` and `to_reference` for specialized layers. Retire duplicated historical conversions and the direct legacy saliency hook after moving callers and assertions. Preserve optimizer identity, specialized backward behavior, live location data and backend adapters.
- **F05.** Skip diagnostic traversal when debug logging is disabled. Reuse trusted bound data where safe. Maintain strict validation for external and changed inputs, FX tracing on hits and exact tile order.
- **F06 and F07.** Distinguish diagnostic REVIEW from numerical PASS. Preserve failures, strict exit codes and original thresholds. Keep examples manual. Improve touched code, test descriptions and MkDocs within these boundaries. Defer broad assembly splits, metadata redesign and new spatial or multi-input features.
- **F08.** Supplement the T48 record with actual revisions, owner evidence and missing checks. Preserve the five unresolved NATTEN discrepancies until supported conclusions are available. Only Stephan approves T49.

## E11 final contract

[Consolidation and examples, #525](issues/E11.md) governs final behavior wherever earlier migration steps, sketches or issue cards differ. Keep the existing public preparation workflow, specialized gradients, optimizer bindings and supported multi-input and multi-output behavior. The following retirements are deliberate.

- **C01 and C02.** Use the intersection of valid crops within each reducer group for safe steps and the union of downstream dependencies for replay. Keep independent heads separate. Handle native addition, multiplication, constants, channel broadcasts and repeated inputs. Check actual resampling phase. One registration supplies tracing, validation, geometry, versioned cache identity and optional streaming behavior. Keep direct calls and instance decorators for modules, functions, methods and streaming layers. Include Tanh. Require explicit configuration or a declared geometry-independent provider.
- **C03.** Before analysis, fingerprinting and installation on every preparation path, require tracked BatchNorm running statistics. Never estimate from tiles. Freeze statistics and affine parameters, keep input gradients and guard forward and replay after mode or gradient changes. Parent training must leave BatchNorm fixed and warn once per engine on conflict. Preserve parameter identity, handle stale gradients and restore prior flags on disable or failure. Use the same frozen reference.
- **C04.** Support trailing-channel `nn.LayerNorm(C)` and NCHW `ChannelLayerNorm`. Reject spatial normalization such as `(H, W, C)`. Preserve epsilon, optional affine and bias, trainable or frozen parameters and channel-only LayerScale. Remove unused location state. Retain specialized gradients until equivalence is demonstrated.
- **C05 and C06.** Expose exact `analyze_geometry(model).minimum_square_tile_size` without a trial size. Keep rectangular bounds, `tile_multiple`, `required_input_alignment` and `for_tile()`. For independent constraints round the larger bound up to the LCM of dimension multiples. Treat origin alignment separately. Require a provable minimum for custom constraints or reject them. Move active math beside providers, preserve backward propagation and remove StreamingMerge, the old rules and graph evaluator, cache builders and sizing entry points. Migrate consumers together.
- **C07.** Reuse one validated analysis per unchanged preparation transaction. Trace FX even on cache hits. Revalidate changed bindings and preserve distributed checks. Use ImageTilePlan for inspection and replay. No real probes, measured fallback, extra tile passes or retained diagnostic tensors.
- **C08 and C09.** Restore every shipped example and factory on the production API. Keep comparisons in `examples/` outside pytest and CI. Stephan selects `auto/cpu/cuda` for compatible manual examples and judges results. Prevent neighborhood attention CPU fallback and require CUDA for NATTEN. Agent and test execution rules remain in force. Migrate consumers before deleting `core/scnn`, historical `layers/streaming*.py` shims and redundant exports. Document import and serialization implications, preserve meaningful checks and record dispositions.

## 1. Scope and boundaries

- Make FX analysis the only way to generate geometry. Remove measured geometry, legacy cache generation and centralized layer conversion rules.
- Keep specialized streaming layers, their custom autograd calculations, reducer behavior and input saliency. Each specialized layer owns its installation and restoration.
- Preserve supported public imports, model factories, Lightning integration, output structures, masks, reducers and existing multi-input and multi-output behavior. Keep the existing examples usable for manual checks.
- Rebuild the test suite around observable results. Document each test in plain language. Deliver complete MkDocs documentation alongside the refactor.
- Leave native replacements for specialized layers, independently tiled input images, functional execution rewriting and the interactive playground for future work.
- Except for [authorized Sol listener groups](interactive-gpu.md), Stephan owns setup, test execution, examples, builds, profiling and historical tiling comparisons. Agents write tests and perform static review. Follow the [owner checkpoints](../../MANUAL_CHECKS.md#when-to-check-the-refactor) and [regression procedure](orchestration.md#owner-checkpoints-and-regression-handling). Pending runs never gate implementation, cleanup, integration or final approval. Do not add benchmark infrastructure, fixed percentage gates or old-versus-new comparison scripts.

**Correctness takes priority.** Reject unsupported spatial behavior with the operator, call site, failed assumption and remedy. Never silently measure geometry, guess a rule from tensor shape or reuse an unverified cache.

## 2. How streaming works

| Stage | Inputs | Work | Result and lifetime |
|---|---|---|---|
| Prepare a model | Native model, registry, tile shape and optional cache | Trace, resolve, validate or calculate geometry, then install specialized layers | Model geometry and runtime bindings for the prepared model |
| Plan an image | Model geometry and actual image dimensions | Compute output dimensions, aligned tile origins, boundaries and placement | One image plan and execution state |
| Execute tiles | Plan, image, optional mask and later output gradients | Run forward, assemble owned outputs or reduce them, then replay for backward when requested | Predictions and accumulated gradients |

**Two rules explain overlap.** Each final spatial output belongs to exactly one tile. Several tiles can contribute to one input gradient. Sum those contributions. Preserve the specialized layers’ handling of overlapping work and the existing replay algorithm.

### Worked example for source, tests and docs

Take an interior 32 × 32 tile and three 3 × 3 convolutions with stride 1, dilation 1 and padding 1. The tile has no true image boundaries. Each convolution preserves the array shape but removes one more reliable position at each artificial edge.

| Stage | Array | Invalid border per side | Valid interior |
|---|---|---|---|
| Input | 32 × 32 | 0 | 32 × 32 |
| First convolution | 32 × 32 | 1 | 30 × 30 |
| Second convolution | 32 × 32 | 2 | 28 × 28 |
| Third convolution | 32 × 32 | 3 | 26 × 26 |

The final interior spans indices `[3, 29)` on each axis. A step of 26 covers adjacent interiors for this simple stride-one example. The last tile may shift back to fit the image. Assign any overlapping output positions once. At a real image edge, use the model’s actual padding semantics. For other models, derive the safe step from all output heads, dependencies and alignment.

During replay, supply gradients for the outputs the tile owns. A pixel near a seam can influence outputs on both sides. Compare its summed gradient and the convolution weight gradients against untiled PyTorch.

## 3. Package responsibilities

The tree shows where to look for behavior. Keep related code together. Create a file only when it has a clear job. Existing compatibility modules are omitted for clarity.

```text
lightstream/
├── streaming.py                   Public preparation API
├── _streaming_setup.py            Preparation flow and distributed coordination
├── _tile_cache_store.py           Filesystem reads and atomic writes
├── visualization.py
├── core/
│   ├── registry.py                Registration, lookup and independent copies
│   ├── defaults.py                Built-ins grouped by family
│   ├── geometry.py                Shared Box, Sides and Lost primitives
│   ├── outputs.py                 Shared output structures and flattening
│   ├── constructor.py             Supported constructor API and delegation
│   ├── normalization.py           Existing input normalization
│   ├── analytical_geometry/
│   │   ├── spatial.py             Feature grids and spatial helpers
│   │   ├── tracer.py              FX tracing and leaf decisions
│   │   ├── binding.py             Call sites, argument binding and graph structure
│   │   ├── forward.py             Forward traversal
│   │   ├── backward.py            Dependency propagation and alignment
│   │   ├── model_geometry.py      Static plan and output size evaluation
│   │   ├── cache.py               Schema, fingerprint, encoding and validation
│   │   ├── errors.py              Actionable geometry diagnostics
│   │   └── operators/
│   │       ├── base.py            Operator contract, context and results
│   │       ├── pointwise/
│   │       │   ├── common.py      Shared pointwise behavior and activations
│   │       │   └── normalization.py
│   │       ├── spatial/
│   │       │   ├── window.py      Shared convolution and pooling mathematics
│   │       │   ├── convolution.py
│   │       │   ├── pooling.py
│   │       │   ├── interpolation.py
│   │       │   └── attention.py
│   │       └── structural/
│   │           ├── elementwise.py
│   │           └── layout.py
│   ├── layers/                    StreamingLayer and specialized implementations
│   ├── engine/
│   │   ├── streaming_engine.py    Public module and orchestration
│   │   ├── preparation.py         Install, restore and roll back layers
│   │   ├── planning.py            ImageTilePlan and tile traversal
│   │   ├── lifecycle.py           Callback binding, dispatch and TileContext
│   │   ├── state.py               Retained forward state and replay inputs
│   │   ├── assembly.py            Output placement and ownership
│   │   ├── tiled_forward.py       Execute forward tiles
│   │   ├── tiled_backward.py      Replay tiles and propagate gradients
│   │   └── saliency.py            Input gradient collection
│   └── reducers/                  Reducer contracts, adapter and implementations
├── models/
└── pl/
```

**Dependency rules.** Analytical geometry must work without the engine. Consolidate `engine/model_outputs.py` and `engine/output_helpers.py`. Move shared flattening, reconstruction and structure checks to `core/outputs.py`. Merge runtime mask handling, placement and stitching in `engine/assembly.py`. Keep the forward loop in `tiled_forward.py`. Use direct imports and remove the engine’s `_shared.py` collection. Avoid import cycles through package exports. Keep registration explicit and deterministic. The engine consumes model geometry without knowing operator formulas or cache encoding.

Keep the existing reducer adapter for its distinct purpose. Keep specialized code for convolution, upsampling, normalization, scaling, merging and attention near its autograd implementation. Do not introduce a parallel layer adapter hierarchy.

## 4. Operator registration and extensions

Use one registry with explicit built-in defaults. Ordinary users call `prepare_streaming` without a registry. External users extend an independent copy and pass it to preparation. Imports must never mutate a global registry.

```python
registry = create_default_registry()
registry.register_module(MyActivation, geometry=PointwiseGeometry())
engine = prepare_streaming(model, tile_size=512, registry=registry)
```

Group operator implementations by the same three families used in the registry. Keep `base.py` shared. Add files only for distinct rules or validations. Simple activations need no individual files.

Group declarations in `core/defaults.py` under pointwise, spatial and structural registration functions. Keep the mathematics, validators and execution code in their respective modules.

```python
registry.register_modules(nn.ReLU, nn.GELU, nn.SiLU, geometry=PointwiseGeometry())
registry.register_function(F.silu, geometry=PointwiseGeometry())
registry.register_module(
    nn.BatchNorm2d,
    geometry=PointwiseGeometry(validate=validate_batch_norm),
)
registry.register_streaming_layer(StreamingConv2d, geometry=Conv2dGeometry())
```

**Keep decorators small.** Support decorators bound to a registry instance for modules, functions, methods and streaming layers. Use the same registration implementation, duplicate checks and cache identity rules as direct calls. Return the decorated definition unchanged. For example, the following binds an opaque operator to a configurable geometry instance.

```python
@registry.register_module(MyOpaqueActivation, leaf=True)
class MyActivationGeometry(PointwiseGeometry):
    """Treat the verified activation as spatially pointwise."""
```

For this class form, instantiate a zero-argument provider once at registration. Prefer direct registration for configured instances. Test that decorating an extension leaves every other registry unchanged.

- Resolve FX module, function and method calls separately. Support individual and bulk registration, independent copies and instance-bound decorators. Reject duplicate targets unless explicitly overridden. Match exact module types by default. Require opt-in for subclasses and reject ambiguous matches.
- Obtain the native reference type from the specialized layer. Resolve each call site during preparation. Precompute runtime bindings so tile execution never consults the registry.
- Trace through unregistered composite modules when possible. A module computing `x * torch.sigmoid(x)` should work without registration when its constituent operations are supported. Allow opaque registered modules to act as leaves.
- A new ordinary pointwise activation needs one declaration per supported FX target. A restricted normalization adds a named validator. A new spatial operator supplies geometry. Only genuinely specialized module execution needs a streaming layer.
- Keep geometry instances configurable and free of per-analysis mutable state. A validator checks mode, axes and configuration before accepting a rule. Reject training-mode stochastic behavior without supported replay semantics. Apply the E11 normalization policy and preserve dropout restrictions.

## 5. Geometry contract

Keep each operator’s forward and backward mathematics together. Traverse the graph in separate forward and backward passes. The following signatures illustrate the contract.

```python
class GeometryOperator(ABC):
    @abstractmethod
    def forward(self, context: OperatorContext) -> ForwardGeometry:
        ...

    @abstractmethod
    def backward(
        self,
        context: OperatorContext,
        forward: ForwardGeometry,
        output_lost: Lost,
    ) -> BackwardGeometry:
        ...
```

| Object | Information it owns |
|---|---|
| OperatorContext | Resolved target, configuration, positional and keyword arguments, constants and spatial operand bindings |
| ForwardGeometry | Output grid and validity, local size transformation, alignment requirements and optional serializable metadata |
| BackwardGeometry | Dependency bounds mapped to the corresponding spatial inputs |
| ModelGeometry | Per-call results, input and output grids, output structure, reducer groups, transforms, minimum tile size, required alignment and safe steps |

Use stable operand bindings so an author need not manipulate raw FX nodes. Preserve structured outputs and repeated operands. A call to an operator is distinct from the module instance. Where shared spatial layers cannot represent conflicting call-site requirements, fail before modifying the model.

### Coordinate conventions and propagation

- Preserve `Spatial` height, width, channels, stride, origin, lost borders, layout and resampling flag. Use height-width order for pairs. The current origin uses twice the input-pixel coordinate to represent half-pixel centers exactly.
- Express invalid borders in positions on the grid they describe. Document order and units for every field. Distinguish the input-relative stride expected by streaming convolution from the output grid stride. Preserve pre- and post-upsampling strides.
- For aligned merges, intersect valid regions. Check grid phase, layout and broadcasting. Route dependencies to both spatial operands in `x + skip` and only to the spatial operand in `x + 1`. Union dependency envelopes across downstream uses.
- Preserve shifted windows, attention neighborhood constraints, interpolation dependencies, reducer head grouping and alignment across heads. Compute minimum tile sizes and safe steps with the existing analytical formulas. Explain impossible configurations with the failing node, dimensions and constraint.
- Avoid real tensors for geometry calculations. Never infer locality solely from an unchanged output shape.

### Custom output dimensions

Allow a provider to define a new size formula through the same geometry interface. For example, an optional `output_size(input_sizes, metadata)` method can evaluate a local transform. Reuse shared formulas for windows and scaling. Pointwise operators inherit unchanged dimensions.

Resolve the formula during preparation, including cache hits. Store its parameters as data. Evaluate dimensions once per image through model geometry. A novel formula must work after a cache round trip without adding a branch to the engine or a second registry.

## 6. Preparation and cache behavior

1. Accept the existing model or factory and options. Preserve `tile_cache_path` and in-memory `tile_cache` as mutually exclusive inputs. Disk caching stays optional.
2. Trace the reference model with FX on every preparation that validates a cache, including hits. Resolve operator definitions and derive output structure, reducer information and a deterministic fingerprint. Remove the two real tile forwards currently used by `_streaming_setup.build_metadata`. Preserve the distinction between public and internal reducer outputs.
3. Validate one schema in analytical geometry. Include graph connectivity, operand order, target identities, geometry versions, relevant constants, configuration, layout, mode and tile shape. Distinguish targets sharing a provider. Allow custom fingerprint data. Exclude ordinary weight values unless a supported rule genuinely depends on them.
4. On a hit, bind the verified providers and reuse the plan without recalculating dependency bounds, safe steps or minimum sizes. On a miss, use the same traced graph for analytical generation.
5. Install specialized modules transactionally. Save newly generated geometry atomically after successful preparation. Keep file operations separate from schema validation.

| Condition | Required behavior |
|---|---|
| No cache requested | Calculate analytical geometry in memory |
| Valid disk or supplied cache | Verify with FX and reuse |
| Missing, stale, malformed or old measured cache in normal mode | Explain rejection where appropriate and regenerate analytically. Replace only a managed disk cache |
| Invalid cache in strict cache-only mode | Fail clearly without regeneration |
| Missing provider, unsupported model or untraceable required operation | Identify the failing target and required action. Never fall back to measurement |
| Installation failure | Roll back and surface the original cause. Do not mask a layer bug as a cache miss |

Keep the cache data-only. Store schema, fingerprint, identities, versions, call-site geometry, transforms, output structure, constraints and reducer metadata. Exclude model instances, executable code, FX nodes, images, tile activations, gradients and run state.

### Remove both kinds of real forward probes

The existing `_prepare_primary` calls `build_metadata` before cache lookup. Two real forwards on a tile capped at 1024 × 1024 inspect ordinary and reducer-passthrough outputs. This code also records executed layer names via hooks. The measured configuration path separately runs a full tile in `_capture_public_output_spec`. Removing the measurement generator alone leaves the two earlier probes in place.

| Existing metadata | Replacement for supported FX graphs |
|---|---|
| Public output structure and paths | Flatten the FX output using `GeometryTrace.output_spec` and the public output paths |
| Internal tensor count and reducer mapping | Expand terminal reducer operands using `heads` and `head_groups`. Verify payload order for fused and multi-input reducers |
| Executed local layer names | Resolve relevant FX module calls by qualified target. Preserve per-call identity and update peer validation |
| Model, tile and configuration fields | Read preparation arguments and module attributes and include resolved graph connectivity in the fingerprint |

Remove the dummy tensors, temporary hooks and reducer mode changes used only by these probes. Exercise cold, warm and stale public preparation with a model that detects real tensor forwards while allowing symbolic FX tracing. Check that returned metadata agrees with actual outputs in a separate reference run. For behavior FX cannot represent, report the limitation explicitly.

In distributed preparation, retain primary-rank file access and geometry generation, share validated data and require compatible local bindings. Verify local models against the cache with FX. Preserve collective error reporting so a failed rank cannot leave peers waiting. Keep supported cache access methods as delegates.

## 7. Specialized layers and engine execution

### Installation and restoration

Each `StreamingLayer` declares `reference_type`, constructs its streaming counterpart through `from_reference(module, geometry)` and restores through `to_reference()`. Keep specialized forward and backward calculations unchanged. Preserve device, dtype, modes, parameters, buffers, gradients, shared references and optimizer bindings across preparation, disable and re-enable.

Validate aliases and wrapper traversal before replacement. Record enough information to undo partial installation, including hooks and reducer bindings. Restore the caller’s model on failure. Keep existing public constructor callbacks distinct from tile lifecycle callbacks.

### Lifecycle and ownership

Expose all six callbacks as optional methods. Collect only implemented callbacks during installation. Rebuild bindings when the installed model changes. Never scan the module tree, allocate GPU state or inspect operator types for callback dispatch in the tile loop.

| Scope | Begin and end methods | Arguments | Lifetime |
|---|---|---|---|
| Image | `begin_image`, `end_image` | `plan` | Through inference or completion of the matching replay |
| Pass | `begin_pass`, `end_pass` | `plan, phase` | One forward or backward replay |
| Tile | `begin_tile`, `end_tile` | `context` | One tile execution within that pass |

Reuse the frozen `ImageTilePlan`. Introduce only one new runtime callback context.

```python
@dataclass(frozen=True)
class TileContext:
    plan: ImageTilePlan
    phase: Phase
    index: int
    input_box: Box
```

Share one context among participating layers for a tile. `input_box.sides` already contains real boundary flags. The existing `Box` is mutable, so ensure saved coordinates remain stable across tiles. Freezing the outer context alone does not ensure this. Keep PyTorch autograd’s per-invocation state separate.

Use paired cleanup for scopes that started successfully. On failure, unwind active scopes, restore reusable state and preserve the original error. Inference releases image state when complete. A delayed backward retains exactly the state needed for that replay. Preserve supported outstanding-session behavior and diagnose unsafe reuse before overwriting live state.

### Engine structure

Remove the six engine mixins. Keep `StreamingEngine` as the public `torch.nn.Module`. Its methods should show the execution order without requiring readers to follow hidden methods on `self`.

- **Forward.** Plan actual image dimensions and heads, initialize reducer and output state, iterate aligned tiles, execute the prepared module, trim invalid borders and assemble owned outputs. Restore the public structure. Preserve masks, CPU output placement and alignment validation.
- **Backward.** Validate gradient structure, map public outputs to internal heads and reuse the recorded forward traversal. Start reducer replay, replay owned gradients, accumulate input and parameter contributions and clean up. Preserve any supported fallback for callers without a recorded plan until the compatibility audit resolves it.
- **State.** Give the engine one owner for retained forward data. Keep replay inputs and reducer state internal. Retire unused `ForwardContext` after checking imports. Avoid duplicating tensors, tile lists and geometry in convenience wrappers.
- **Helpers.** Pass explicit dependencies to functions for planning, assembly and replay. Use classes for coherent state and behavior. Avoid recreating a mixin through free functions that accept an unrestricted engine as `self`.

## 8. Rebuild the test suite

Prefer FP64 CUDA for numerical correctness wherever supported. Preserve lower-precision production checks separately. Use [multi-size fixtures and failure diagnostics](../../tests/README.md#fp64-verification) and the [bounded v2 listener policy](interactive-gpu.md). The latter is the sole execution exception to Stephan's manual role, only after an explicit session handoff. Deferred NATTEN comparisons stay outside automated groups.

Start from the [plain-language inventory](test-inventory.md) of 267 test functions across 37 files. For every check record its purpose, expected result, replacement location and reason to keep, replace, merge or retire it. Maintain a reader-facing guide in `tests/README.md` alongside the suite and link it from the MkDocs testing guide. Include the CPU or GPU requirement, how to run each group and what a failure means. Update the guide whenever tests move. Preserve useful regression cases through migration. Replace measurement-specific and implementation-coupled tests once their observable guarantees are covered. Keep scripts for manual exploration in examples.

| Test area | Evidence of success |
|---|---|
| `tests/geometry/` | Hand-derived borders, shapes, origins, alignment, minimum sizes and dependencies match analytical results, including invalid cases |
| `tests/preparation/` | Public cold, warm and stale paths work without real tile probes. Changes to connectivity, mode, tile shape and operator versions invalidate correctly |
| `tests/engine/` | Rectangular images, shifted final tiles, edges, single tiles and mixed strides have complete coverage, unique ownership and correct replay |
| `tests/layers/` | Specialized calculations, layer restoration, aliases, failure rollback, mode, hooks and optimizer updates remain correct |
| `tests/reducers/` | Masks, pooled outputs, one-shot contributions, reducer gradients and replay state agree with direct reductions |
| `tests/equivalence/` | Outputs, parameter gradients, input gradients and saliency agree with ordinary PyTorch across representative architectures |
| `tests/extensions/` | External pointwise, composite, custom sizing and specialized layer examples work through public interfaces. Registry copies remain isolated |
| `tests/integration/` | Public imports, constructors, training integrations, distributed failures and supported optional backends retain their contracts |

**Independent reference.** Share a small equivalence helper with matched parameters, input data, seeds, model modes and upstream gradients. Use independent model copies. Check shapes and structure before values. Set and justify tolerances by precision. Report the failing head or parameter, error magnitude and relevant tile configuration. Keep mathematical expectations independent of production helpers.

Include small CNN, residual, ConvNeXt, segmentation, neighborhood attention, reducer and structured-output cases where supported. Preserve the mixed-stride case with coarse features, upsampled detail and a pooled prediction, with and without a mask. Compare every head, the input gradient and encoder gradients. Test supported compilation and mixed precision separately where required.

**Execution policy.** Target a default suite of CPU-safe non-model checks only. In tests, all neural network execution, including reference models, equivalence checks and NATTEN, requires explicit GPU selection with no CPU fallback. Preserve numerical coverage. Document actual selectors and gaps in [MANUAL_CHECKS.md](../../MANUAL_CHECKS.md). Until safe selection is established, avoid unrestricted pytest. Only the explicitly authorized [v2 listener](interactive-gpu.md) is exempt from owner-only execution. These instructions supersede earlier ticket examples.

Update `pytest.ini` and `.github/workflows/run_test.yaml` together with file moves. The existing production NATTEN job selects a single file by path. Keep real-backend verification available as a manual option outside required PR checks. When explicitly invoked, diagnose missing prerequisites and empty selections. Keep CPU stand-ins clearly separate. Report skips and unavailable environments honestly.

## 9. Readability and documentation

Use four-space indentation, consistent formatting, descriptive names, explicit imports and type annotations aligned with actual return values. Keep orchestration readable at a glance. Extract a helper when it names a meaningful operation or removes duplicated logic. Avoid opaque abbreviations and unnecessary one-use wrappers.

Use NumPy-style docstrings for public interfaces and important internal mathematics. Explain purpose, parameters, returns, side effects, errors and relevant examples. Document coordinate units, axis order, indexing, boundary assumptions, mutation and ownership where they matter. Comments should explain why a constraint exists, especially around alignment, overlap and autograd. Remove stale comments and docstrings that repeat signatures.

### Complete MkDocs site

Deliver the full documentation with the refactor. Defer the interactive playground only. Extend the existing Material site in `docs/` and `mkdocs.yml`. Use the configured MathJax support for equations and mkdocstrings for API reference pages. Keep the README concise and link to the main learning paths.

| Section | Required content |
|---|---|
| Getting started | Installation, CPU and optional GPU dependencies, a first streamed prediction and training step, supported models, limitations and common setup errors |
| Concepts and mathematics | Receptive fields, valid regions, strides and origins, forward and backward geometry, dependency bounds, alignment, minimum tile size, safe steps, shifted tiles, ownership, gradient accumulation, reducers and numerical equivalence |
| Architecture | A diagram from preparation through image planning to replay. For each component explain its purpose, inputs, outputs, state lifetime, assumptions, source location and interactions. Include FX, the registry, analytical cache, layer installation, callbacks, assembly, saliency and cleanup |
| Worked CNN walkthrough | Follow the example in section 2 through a real FX trace, per-node values, a cache excerpt, tile origins, boundary crops, stitched predictions and summed gradients. Show an interior tile and a shifted final tile with static diagrams |
| Tutorials and models | Runnable examples for PyTorch and Lightning, classification, segmentation, neighborhood attention, masks, structured outputs and custom networks. Explain model-specific constraints and optional dependencies |
| Developer guide | Show how to trace a composite, register a pointwise activation, validate normalization, implement custom geometry and sizing, add a specialized layer or reducer, test an extension and contribute documentation |
| API reference | Generate public signatures and NumPy-style docstrings from the implemented imports. Cover preparation, registry, geometry contracts, layers, engine, reducers, model factories and Lightning. Cross-link reference entries and worked examples |
| Testing and troubleshooting | Explain what the CPU and GPU groups verify, how to select them, how to interpret failures and where to find the test inventory. Cover unsupported graphs, alignment errors, cache invalidation and migration from measured caches |

### Documentation acceptance

- Update related pages in each migration phase. Reconcile existing tutorials, model pages and legacy interface guidance with the final behavior. Keep useful existing links working or redirect them.
- Agents review source links, API references and example code. Stephan builds with `mkdocs build --strict` and checks navigation, rendered equations, diagrams and generated API entries.
- Stephan runs examples against the final API, selecting devices under the E11 example policy. Compare the CNN walkthrough with the same expected values used in tests.
- Include available build and example results in the handoff. Mark missing results unverified. Publishing the site is a separate action.

## 10. Migration order and exit criteria

Keep each change reviewable. Update the relevant docs and tests in the same phase. The table describes expected behavior. Distinguish reviewed implementation from runtime evidence. Pending owner runs do not block phases. Investigate reported regressions before relying on affected behavior.

| Phase | Change | Exit criterion |
|---|---|---|
| 1. Inventory and reference | Map public imports, callbacks, examples, cache modes, existing tests and supported models. Establish the independent reference helper | Review forward and backward comparisons before production changes. Reserve model execution for GPU |
| 2. Separate shared behavior | Extract output structure helpers and runtime sizing, alignment and traversal from legacy measurement code | Both passes still plan and replay correctly. Geometry no longer imports the engine |
| 3. Prove the extension interface | Implement registry copies, defaults, binding and configurable providers. Exercise a composite, activation and convolution | One registration supports a new pointwise target. External code needs no internal edits |
| 4. Migrate analytical mathematics | Move operator rules by family and separate graph traversal. Preserve existing formulas, branches, heads and reducer groups | Hand-derived geometry and model equivalence checks pass. Custom output sizing works |
| 5. Integrate analytical preparation | Route public setup through FX, schema validation and data-only plans. Cover distributed installation and errors | Cold, warm, stale, supplied and strict cache paths pass without real probes or measured fallback |
| 6. Move layer installation | Transfer conversion and restoration into specialized classes. Preserve custom autograd and reducer adapter semantics | Round trips, partial failure, shared references and optimizer behavior pass |
| 7. Simplify execution | Replace mixins with explicit orchestration, bind callbacks, consolidate state and preserve tile replay | Inference, delayed backward, failure cleanup, saliency and structured gradients pass |
| 8. Remove obsolete paths | Delete measurement-only hooks, probes, options, dispatch lists, redundant contexts and centralized conversion after auditing dependencies | No production path requires measured geometry. Supported imports and examples still work |
| 9. Finish and hand off | Complete the test inventory, CI selection and full MkDocs build and example checks. Record actual APIs and deviations | Report verified checks, unavailable checks and manual verification still pending |

### Removal and compatibility checks

- Audit `engine/tile_geometry_measurement.py` before deleting it. Both passes currently rely on runtime sizing and step helpers. Preserve their behavior in geometry and planning.
- Replace `engine/tile_cache.py` and move static model geometry out of the engine. Remove the measurement branch in model configuration, the metadata probes and measurement-only statistical machinery. Keep any unrelated runtime use discovered during the audit.
- Remove `layer_conversion.py`, `_CONVERSION_RULES`, duplicate pointwise and streaming type lists, and obsolete monolithic rule dispatch after their responsibilities move. Avoid a temporary legacy package unless needed for a safe migration.
- Audit public aliases, `core/scnn`, constructor and cache entry points, factory and Lightning callers, examples and supported preparation callbacks. Migrate consumers and retire E11 historical paths. Document any unavoidable change and its migration path.

## 11. Completion and handoff

The implementation report should include the resulting tree, actual extension signatures, legacy removals, compatibility changes, documentation entry points and test results by environment. Highlight skipped checks and unresolved limits. Show an external extension that requires no edits to Lightstream.

Stephan will run existing examples on his machines to compare preparation cost, tile counts and placement, throughput and peak memory with prior behavior. Preserve access to those examples and identify representative commands from the existing usage guides. Identify unrun GPU checks as owner-run and unverified. Only Stephan may accept or explicitly defer pending checks at T49. A passing CPU suite alone cannot establish GPU performance or parity.
