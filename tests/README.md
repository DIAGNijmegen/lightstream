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

```powershell
$env:LIGHTSTREAM_REQUIRE_NATTEN = '1'
python -m pytest -ra tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
```

This selection requires CUDA and real NATTEN, verifies that the backend executes on CUDA, and compares tiled and direct outputs, input and parameter gradients, and one SGD step. Missing prerequisites are errors when `LIGHTSTREAM_REQUIRE_NATTEN=1`. It does not cover the separate two-worker Gloo failure handshakes. A safe GPU-only selector for the broader baseline model suite remains to be established by T03 and T40; do not infer coverage from this smoke test.

## Additions outside the baseline

T02 added `tests/equivalence/test_reference.py`, covering shifted CPU residual outputs, input and named parameter gradients, and diagnostic negatives. T07 added `tests/preparation/test_registry.py`, covering isolated registry copies, ambiguous targets, decorators, import order, replacement, and cache identity. These concurrent additions are integrated on `refactor`, do not displace baseline checks, and have no runtime result asserted here. Check the actual integrated revision before relying on their paths.

The specialized layer contract can be checked without a model forward: `python -m pytest -ra tests/layers/test_layer_contract.py`. It checks reference conversion, parameter identity, optional callbacks and registry inference; it does not exercise engine dispatch.
