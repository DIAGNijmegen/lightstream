# Test guide

Tests are grouped by the part of Lightstream they exercise:

- `engine/`: tiling, output assembly, saliency, and reducer integration.
- `layers/`: specialized layers, restoration, and neighborhood attention.
- `reducers/`: formulas, adapters, masks, and replay.
- `models/`: model constructors and variants.
- `modules/`: public preparation, caches, and distributed coordination.
- `test_gradient_comparison_examples.py`: example gradient diagnostics.

The historical [baseline inventory](../planning/refactor/test-inventory.md) records 267 named definitions in 37 files before parametrization. The [coverage map](coverage-map.md) records planned destinations and dispositions. A definition can generate multiple cases; optional imports can prevent collection. Read the map when a test moves or an assertion about removed measurement machinery is replaced.

Stephan owns collection and execution. Use exact selections from the [revision guide](../MANUAL_CHECKS.md). Record skipped or unavailable checks separately.

See [manual checks](../MANUAL_CHECKS.md) for the strict CUDA smoke and distributed selector gap.

## Additions outside the baseline

T02 added `tests/equivalence/test_reference.py`, covering shifted CUDA residual outputs, input and named parameter gradients, and CPU-safe diagnostic negatives. T07 added `tests/preparation/test_registry.py`, covering isolated registry copies, ambiguous targets, decorators, import order, replacement, and cache identity. These concurrent additions are integrated on `refactor`, do not displace baseline checks, and have no runtime result asserted here. Check the actual integrated revision before relying on their paths.

The specialized layer contract can be checked without a model forward: `python -m pytest -ra -m cpu_safe tests/layers/test_layer_contract.py`. It checks reference conversion, parameter identity, optional callbacks and registry inference; it does not exercise engine dispatch.

See [tile ownership and mask placement](../MANUAL_CHECKS.md#tile-ownership-and-mask-placement) for mask validation, equivalent grids, mixed outputs and unique shifted-edge ownership. The original reducer mask sharing case now imports the declared state directly and is retained in its original location.

See [callback order and cleanup](../MANUAL_CHECKS.md#callback-order-and-cleanup) for binding callbacks once, inference order, delayed replay and cleanup after nested failures.

The [operator cases](geometry/test_operator_contract.py) use grids, scalar constants and positional and keyword references. Two calls share one provider. Check that the first result survives a differently configured call. See [the quick guide](../MANUAL_CHECKS.md#local-operator-geometry) for the exact selection.

See [window geometry](../MANUAL_CHECKS.md#window-geometry) for asymmetric windows, half-pixel centers and replay bounds.

## Device selection (T03)

The `cpu_safe` default selects audited non-model cases. Unclassified cases are tagged `legacy` pending an audit. Default collection excludes three files that import optional NATTEN at module scope. These exclusions are outside the skip and deselection totals.

Use the [owner guide](../MANUAL_CHECKS.md#2-quick-non-model-checks) for setup, collection and expected outcomes. This focused selection covers the registry, diagnostics, exports, shared output structure, synthetic marker behavior and the equivalence helper's data-only controls.

```sh
python -m pytest -ra -m cpu_safe tests/preparation/test_registry.py tests/engine/test_saliency_diagnostics.py tests/layers/test_layers_package.py tests/engine/test_output_structure_forward_backward.py tests/engine/test_shared_outputs.py tests/test_device_selection.py tests/equivalence/test_reference.py::test_diagnostics_detect_perturbation_and_preflight tests/equivalence/test_reference.py::test_preflight_reports_structure_shape_dtype_and_missing tests/equivalence/test_reference.py::test_relative_tolerance_is_scaled_by_reference tests/equivalence/test_reference.py::test_model_equivalence_rejects_missing_cuda_before_model_call tests/equivalence/test_reference.py::test_model_equivalence_rejects_cpu_data_before_model_call
```

Expect 32 passes. The two data-only planning and geometry files in the guide add 11 default cases. A negative-control failure such as `model must not run` indicates that a guard allowed execution to start. Record the SHA and test ID.

The `cuda` marker covers four equivalence checks, two replay precisions and one strict NATTEN smoke. The `natten` marker selects that smoke alone. Use the exact paths, preflight and environment in [sections 3 and 4](../MANUAL_CHECKS.md#3-cuda-engine-check). A missing or skipped backend leaves GPU behavior unverified. Wider legacy model and attention cases still require a device audit before use. Record the SHA, failures, skips and device with each owner result.

**Runtime unverified — owner-run.**
