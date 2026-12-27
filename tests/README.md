# Test guide

Tests are grouped by the part of Lightstream they exercise:

- `engine/`: tiling, output assembly, saliency, and reducer integration.
- `layers/`: specialized layers, restoration, and neighborhood attention.
- `reducers/`: formulas, adapters, masks, and replay.
- `models/`: model constructors and variants.
- `modules/`: public preparation, caches, and distributed coordination.
- `test_gradient_comparison_examples.py`: example gradient diagnostics.

The historical [baseline inventory](../planning/refactor/test-inventory.md) records 267 named definitions in 37 files before parametrization. The [coverage map](coverage-map.md) records planned destinations and dispositions. A definition can generate multiple cases; optional imports can prevent collection. Read the map when a test moves or an assertion about removed measurement machinery is replaced.

Stephan owns collection and execution except for the [explicitly authorized Sol listener](../planning/refactor/interactive-gpu.md). Use exact selections from the [revision guide](../MANUAL_CHECKS.md). Record skipped or unavailable checks separately.

See [manual checks](../MANUAL_CHECKS.md) for the strict CUDA smoke and distributed selector gap.

## FP64 verification

The [tile matrix](equivalence/test_tile_matrix.py) compares independent full-image and streamed CUDA models. It checks outputs, input gradients and every named parameter gradient for a convolution, a residual network and a masked mean reducer. Each image uses one native reference across tile choices. Seeds, weights, masks and upstream gradients stay fixed.

| Image | Square tile width | What it exercises |
|---|---|---|
| 12×12, 13×15 | 12 | Single tile and just beyond it |
| 17×19 | 12, 16 | Same image with different seams |
| 21×21, 22×22, 23×23 | 12 | Either side of the two-tile span for the padded 3×3 convolution |
| 24×24, 33×35 | 12, plus 16 for 33×35 | Exact double and shifted final tiles beyond double |

The full matrix has 24 pytest items and 30 comparisons. For a manual run on a CUDA machine use `python -m pytest -q -m cuda tests/equivalence/test_tile_matrix.py --maxfail=3`. Sol uses only the linked listener groups. For new network fixtures choose feasible sizes around their own valid stride and crop transitions. Defer unsupported FP64 cases such as NATTEN in this workflow.

These small FP64 fixtures use the reference checks' fixed absolute and relative allowances of 1e-11 and 1e-9 respectively. These are fixture-specific regression thresholds. For other models justify tolerances independently. Inspect structural failures and nonfinite values first. For numerical failures, start with the coordinate with the largest error divided by its local allowance. Compare seams, crossings, borders and interior for spatial errors. A shifted pattern or missing gradient needs investigation.

For a failing convolution weight, one replay compares spatial contributions and accurately sums the computed products with `math.fsum`. Equal maps and sums with differing raw gradients support an accumulation-order explanation. A large ratio of absolute term sum to absolute total indicates cancellation. Changed operands, moved contributions or unstable replay leave the cause unresolved. Keep failures visible in every case. Never increase a tolerance automatically.

The [diagnostic cases](equivalence/test_diagnostics.py) exercise error ranking, nonfinite values and equal sums with displaced contributions. The [summary cases](equivalence/test_verification_summary.py) check the listener's interpretation of synthetic reports without launching a model or contacting the cluster.

### Public setup controls

[Public preparation and cache reuse](../MANUAL_CHECKS.md#public-preparation-and-cache-reuse) runs symbolic setup, rollback, defensive cache handling and CLI validation. [Two-rank preparation](../MANUAL_CHECKS.md#two-rank-preparation-on-data-only) uses two time-bounded Gloo workers. [Public CUDA output shapes](../MANUAL_CHECKS.md#public-cache-output-on-cuda) separates single-device shapes from dual-device prediction. The marked CUDA prediction requires its own opt-in. No optional attention backend is required. The 377 default cases include eight gated symbolic Gloo cases. Expect 369 runnable by source count before other environment-dependent skips. The four CUDA reference items at T22 remain owner-only except for the separately approved single dispatch in the `preparation` group.

## Additions outside the baseline

T02 added `tests/equivalence/test_reference.py`, covering shifted CUDA residual outputs, input and named parameter gradients, and CPU-safe diagnostic negatives. T07 added `tests/preparation/test_registry.py`, covering isolated registry copies, ambiguous targets, decorators, import order, replacement, and cache identity. These concurrent additions are integrated on `refactor`, do not displace baseline checks, and have no runtime result asserted here. Check the actual integrated revision before relying on their paths.

The specialized layer contract can be checked without a model forward: `python -m pytest -ra -m cpu_safe tests/layers/test_layer_contract.py`. It checks reference conversion, parameter identity, optional callbacks and registry inference; it does not exercise engine dispatch.

See [tile ownership and mask placement](../MANUAL_CHECKS.md#tile-ownership-and-mask-placement) for mask validation, equivalent grids, mixed outputs and unique shifted-edge ownership. The original reducer mask sharing case now imports the declared state directly and is retained in its original location.

See [callback order and cleanup](../MANUAL_CHECKS.md#callback-order-and-cleanup) for binding callbacks once, inference order, delayed replay and cleanup after nested failures.

The [operator cases](geometry/test_operator_contract.py) use grids, scalar constants and positional and keyword references. Two calls share one provider. Check that the first result survives a differently configured call. See [the quick guide](../MANUAL_CHECKS.md#local-operator-geometry) for the exact selection.

See [window geometry](../MANUAL_CHECKS.md#window-geometry) for asymmetric windows, half-pixel centers and replay bounds.

See [pointwise geometry](../MANUAL_CHECKS.md#pointwise-geometry) for activation geometry, feature counts and evaluation mode.

See [interpolation geometry](../MANUAL_CHECKS.md#interpolation-geometry) for interpolation phase, alignment and shared input dependencies.

See [attention borders](../MANUAL_CHECKS.md#attention-borders) for valid local queries and shifted neighborhoods at true image edges.

See [structural geometry](../MANUAL_CHECKS.md#structural-geometry) for merge alignment, repeated bindings and normalization after permutation.

See [convolution windows](../MANUAL_CHECKS.md#convolution-windows) for stride, dilation, dependency borders and doubled origins.

See [pooling windows](../MANUAL_CHECKS.md#pooling-windows) for default pool stride, dilation and bounded input support.

See [symbolic call binding](../MANUAL_CHECKS.md#symbolic-call-binding) for opaque roots, shared calls and masked reducer groups.

See [attention conversion](../MANUAL_CHECKS.md#attention-conversion) for projection aliases and per-image query reset.

See [normalization and scaling](../MANUAL_CHECKS.md#normalization-and-scaling) for hook types, normalization children, aliases and placement.

See [registry isolation](../MANUAL_CHECKS.md#registry-isolation) for external registration, isolated defaults and constant operand binding.

See [convolution identity](../MANUAL_CHECKS.md#convolution-identity) for tied weight bindings, reduced precision and replay position.

See [interpolation installation](../MANUAL_CHECKS.md#interpolation-installation) for pre- and post-scale strides, reverse support and hook restoration.

See [forward grid planning](../MANUAL_CHECKS.md#forward-grid-planning) for operand binding, repeated calls and rectangular image sizes.

See [reversible installation](../MANUAL_CHECKS.md#reversible-installation) for ordered reducer groups, restoration, aliases and install failure recovery.

See [reverse geometry and alignment](../MANUAL_CHECKS.md#reverse-geometry-and-alignment) for reverse dependencies and replay steps for rectangular grids.

See [analytical cache identity and reuse](../MANUAL_CHECKS.md#analytical-cache-identity-and-reuse) for cache identity, rejection and rebinding without running a model.

See [atomic cache storage](../MANUAL_CHECKS.md#atomic-cache-storage) for atomic replacement, isolated file handling and recovery of stored data.

See [hand-calculated geometry and external sizing](../MANUAL_CHECKS.md#hand-calculated-geometry-and-external-sizing) for independent geometry and user-defined image sizing across tile plans.

See [analytical setup and installation](../MANUAL_CHECKS.md#analytical-setup-and-installation) for probe-free setup, rollback, cold and warm plans and separate CUDA metadata comparisons.

See [public preparation and cache reuse](../MANUAL_CHECKS.md#public-preparation-and-cache-reuse) for public registry and cache activation, rollback and old comparison diagnostics.

See [forward lifetime and delayed replay](../MANUAL_CHECKS.md#forward-lifetime-and-delayed-replay) for session storage and restoration around forward and delayed replay.

See [backward replay controls](../MANUAL_CHECKS.md#backward-replay-controls) for gradient structure, replay order and cleanup after partial failure.

See [input gradient capture](../MANUAL_CHECKS.md#input-gradient-capture) for saliency at shifted tile boundaries and cleanup after interruption.

See [reducer masks and shared gradients](../MANUAL_CHECKS.md#reducer-masks-and-shared-gradients) for fully masked payloads and reducer gradient accumulation across domains.

See [engine composition and public aliases](../MANUAL_CHECKS.md#engine-composition-and-public-aliases) for public compatibility paths, plan installation and restoration.

See [specialized layers](../MANUAL_CHECKS.md#specialized-layers) for operator geometry and explicit device selection for layer controls.

See [public preparation and rollback](../MANUAL_CHECKS.md#public-preparation-and-rollback) for transactional public preparation, callbacks and distributed failure handling.

See [whole image parity](../MANUAL_CHECKS.md#whole-image-parity) for ownership, optimizer movement and full input gradients at shifted edges.

See [analytical setup after probe retirement](../MANUAL_CHECKS.md#analytical-setup-after-probe-retirement) for direct and public analytical setup, cold and strict cache ownership, removed helper diagnostics.

## Device selection (T03)

The `cpu_safe` default selects audited non-model cases. Unclassified cases are tagged `legacy` pending an audit. Default collection excludes the attention model variants file with a module-scope backend import. Named constructor checks use a meta-device stand-in that rejects module calls and backend loading. The layer checks load the optional backend only after GPU checks. These exclusions are outside the skip and deselection totals.

Use the [owner guide](../MANUAL_CHECKS.md#2-quick-non-model-checks) for setup, collection and expected outcomes. This focused selection covers the registry, diagnostics, exports, shared output structure, synthetic marker behavior and the equivalence helper's data-only controls.

```sh
python -m pytest -ra -m cpu_safe tests/preparation/test_registry.py tests/engine/test_saliency_diagnostics.py tests/layers/test_layers_package.py tests/engine/test_output_structure_forward_backward.py tests/engine/test_shared_outputs.py tests/test_device_selection.py tests/equivalence/test_reference.py::test_diagnostics_detect_perturbation_and_preflight tests/equivalence/test_reference.py::test_preflight_reports_structure_shape_dtype_and_missing tests/equivalence/test_reference.py::test_relative_tolerance_is_scaled_by_reference tests/equivalence/test_reference.py::test_model_equivalence_rejects_missing_cuda_before_model_call tests/equivalence/test_reference.py::test_model_equivalence_rejects_cpu_data_before_model_call
```

Expect 32 passes. The two data-only planning and geometry files in the guide add 11 default cases. A negative-control failure such as `model must not run` indicates that a guard allowed execution to start. Record the SHA and test ID.

The focused `cuda` marker covers four equivalence checks, two replay precisions, four CUDA preparation controls, two cache prediction shapes, one two-device Gloo prediction and one strict NATTEN smoke. See the [preparation against direct cuda outputs](../MANUAL_CHECKS.md#preparation-against-direct-cuda-outputs) for the exact selection. The separate FP64 matrix adds 24 CUDA items across three families. The default data-only selection also includes three numerical diagnostics and seven synthetic listener checks. The layer matrix selects 63 ordinary CUDA cases plus separate BF16 and compilation checks. The `natten` marker selects one smoke and 21 additional hardware cases across two files. Use the exact paths, preflight and environment in [sections 3 and 4](../MANUAL_CHECKS.md#3-cuda-engine-check). A missing or skipped backend leaves GPU behavior unverified. See [specialized layer selectors](../MANUAL_CHECKS.md#specialized-layers-on-cuda) for the audited suites. Record the SHA, failures, skips and device with each owner result.

**Runtime unverified — owner-run.**
