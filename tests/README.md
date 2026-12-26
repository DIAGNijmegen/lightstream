# Test guide

Tests are grouped by the part of Lightstream they exercise:

- `engine/`: tiling, output assembly, saliency, and reducer integration.
- `layers/`: specialized layers, restoration, and neighborhood attention.
- `reducers/`: formulas, adapters, masks, and replay.
- `models/`: model constructors and variants.
- `modules/`: public preparation, caches, and distributed coordination.
- `test_gradient_comparison_examples.py`: example gradient diagnostics.

The historical [baseline inventory](../planning/refactor/test-inventory.md) records 267 named definitions in 37 files before parametrization. The [coverage map](coverage-map.md) records planned destinations and dispositions. A definition can generate multiple cases; optional imports can prevent collection. Read the map when a test moves or an assertion about removed measurement machinery is replaced.

Stephan owns all test execution and collection. The baseline has no verified safe default selector for model workloads: some cases choose devices automatically or reach CUDA indirectly, and plain pytest can select model tests on CPU. Do not use a broad suite or subsystem command as a GPU-only model selection. GPU and NATTEN results are **Runtime unverified — owner-run** unless Stephan supplies results for the reviewed revision.

See the integrated [manual checks](../MANUAL_CHECKS.md) for owner selections and expected outcomes. For Stephan, the explicitly CUDA-only real NATTEN smoke can be selected in a compatible NATTEN environment from the repository root:

Use the strict NATTEN command in the manual checks guide, adding `-m natten` to its exact test ID.

This selection requires CUDA and real NATTEN, verifies that the backend executes on CUDA, and compares tiled and direct outputs, input and parameter gradients, and one SGD step. Missing prerequisites are errors when `LIGHTSTREAM_REQUIRE_NATTEN=1`. It does not cover the separate two-worker Gloo failure handshakes. A safe GPU-only selector for the broader baseline model suite remains to be established by T03 and T40; do not infer coverage from this smoke test.

## Additions outside the baseline

T02 added `tests/equivalence/test_reference.py`, covering shifted CUDA residual outputs, input and named parameter gradients, and CPU-safe diagnostic negatives. T07 added `tests/preparation/test_registry.py`, covering isolated registry copies, ambiguous targets, decorators, import order, replacement, and cache identity. These concurrent additions are integrated on `refactor`, do not displace baseline checks, and have no runtime result asserted here. Check the actual integrated revision before relying on their paths.

## Device selection (T03)

The default `cpu_safe` marker selects audited registry, diagnostic, layer-export,
output-structure and device-selection checks. This is a conservative starting point, not the
full CPU suite. Collection of the full tree can still expose missing optional
or broken imports before marker filtering; until audited, use the exact paths
below for the default owner check. Unclassified cases carry `legacy` for review and are not
claimed as covered. T40 and the relevant test owners must classify or migrate
remaining checks without deleting their assertions.

```sh
python -m pip install -e '.[test]'
python -m pytest -ra -m cpu_safe tests/preparation/test_registry.py tests/engine/test_saliency_diagnostics.py tests/layers/test_layers_package.py tests/engine/test_output_structure_forward_backward.py tests/engine/test_shared_outputs.py tests/test_device_selection.py tests/equivalence/test_reference.py::test_diagnostics_detect_perturbation_and_preflight tests/equivalence/test_reference.py::test_preflight_reports_structure_shape_dtype_and_missing tests/equivalence/test_reference.py::test_relative_tolerance_is_scaled_by_reference tests/equivalence/test_reference.py::test_model_equivalence_rejects_missing_cuda_before_model_call tests/equivalence/test_reference.py::test_model_equivalence_rejects_cpu_data_before_model_call
```

Expect 32 passed cases (and deselection of other cases in the named files). Explicit `-m cuda` and `-m natten` replace the default
marker expression. They identify only the CUDA replay precision case (two
parameters, bfloat16 may skip) and the real NATTEN smoke (one case). An
explicit CUDA allocation and the preflight in `MANUAL_CHECKS.md` are required.
Use the exact GPU smoke command in that guide with `-m natten`; strict backend
checking is for this manually requested case only. The other CUDA-marked legacy
cases and the broader NATTEN module are not yet audited as safe selectors.
No model should be run on CPU. An empty selection or a skip is not a pass.
All selections and dependencies are **Runtime unverified — owner-run**.

The two equivalence parity cases, tied-parameter copy case, and mixed-buffer
negative are CUDA-only. After the CUDA preflight in MANUAL_CHECKS.md, select
individual IDs with `-m cuda`; never run these models on CPU. The safe CPU
selection includes missing-CUDA and CPU-input rejection checks. The measured
constructor was inspected for `statistics_on_cpu=False`; runtime device
behavior remains unverified.
