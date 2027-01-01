# Testing and troubleshooting

Start with the plan when an output has the wrong size. For an error in a pixel value or gradient, compare against the original model on the same CUDA device. Use the [owner guide](https://github.com/DIAGNijmegen/lightstream/blob/refactor/MANUAL_CHECKS.md) from the revision you are checking for the exact selection, prerequisites and reporting steps. The commands below are manual checks. Their expected results come from the fixtures. Execution on the integrated revision is pending.

## Check the grid without running a model

From the repository root, follow [installation](getting_started/installation.md) to install the test extra and Matplotlib. Use the default `cpu_safe` selection for audited checks such as dimensions, data, registry contracts and cache structure. For a shifted last tile, narrow that selection to two files.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_live_planning_data.py tests/engine/test_static_model_geometry.py
```

Expect 12 passes. Five planning cases include a 25 × 31 image with nine tile origins. The last origin is (14, 18). For a 21 × 41 image, a step of (6, 12) gives a 3 × 4 grid whose final origin snaps to (10, 28). A separate multi-head case has a common step of (12, 12). Seven geometry cases cover identity, cache compatibility, imports and snapshots. Changing a source border from 1 to 7 must leave the saved value at 1. Trace an unexpected origin back to the [shared step and final shift](tiling_systems.md).

Pytest applies `-m cpu_safe` by default. Changing the marker can change which optional modules are imported during collection. Use the exact paths listed for each hardware check. Cases tagged `legacy` still need a device audit. The [device selection guide](https://github.com/DIAGNijmegen/lightstream/blob/refactor/tests/README.md#device-selection-t03) describes the default exclusions and the opt-in distributed cases. Leave `LIGHTSTREAM_RUN_GLOO` unset for ordinary checks.

## Compare predictions and gradients on CUDA

Install the general test environment and complete [the CUDA preflight](https://github.com/DIAGNijmegen/lightstream/blob/refactor/MANUAL_CHECKS.md#3-cuda-engine-check) before creating either model. Stop if the device is unavailable.

```sh
python -c "import torch, sys; print(torch.__version__, torch.version.cuda); sys.exit('STOP: CUDA unavailable') if not torch.cuda.is_available() else print(torch.cuda.get_device_name(0))"
```

On a CUDA workstation, start with the FP64 convolution, residual and masked mean matrix.

```sh
python -m pytest -ra -m cuda --maxfail=3 tests/equivalence/test_tile_matrix.py
```

Expect **24 cases and 30 comparisons**. A 12 × 12 tile covers one image exactly. The 13 × 15 input moves the last tile. The 33 × 35 input uses both 12 and 16 pixel tiles, so a seam moves while the reference stays fixed. Check all outputs, input gradients and named parameter gradients. A skip leaves that case open.

For a separate convolution comparison, use the CUDA device explicitly. The strict flag returns a failure status on a numerical mismatch.

```sh
python -m examples.tiling.compare_analytical_cnn --device cuda --strict
```

Expect both the single convolution and the small CNN to agree with untiled PyTorch. Keep distributed CUDA, compilation and [real neighborhood attention](https://github.com/DIAGNijmegen/lightstream/blob/refactor/MANUAL_CHECKS.md#4-real-natten-on-cuda) in their dedicated environments. The convolution checks require no attention backend.

## NATTEN route checks

The [NAT guide](models/nat.md#selecting-the-natten-gemm-route) explains how
applications select NATTEN's process-wide GEMM setting. These manual CUDA
checks compare the same five reported cases with GEMM off and on. They retain
the original full-frame versus streaming assertions and their tolerances, as
well as the independent FP64 full-frame and tiled comparisons. The
asymmetric-bias control must pass before interpreting the FP64 reference.

Run each command separately from the repository root in the compatible NATTEN
environment described in the NAT guide. Both select 11 CUDA cases. The
test-only environment variables scope and restore the NATTEN route, NATTEN
TF32 and PyTorch IEEE FP32 settings; they do not configure application runs.

```sh
LIGHTSTREAM_REQUIRE_NATTEN=1 \
LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1 \
LIGHTSTREAM_NATTEN_DISABLE_TF32=1 \
LIGHTSTREAM_NATTEN_GEMM_ROUTE=off \
  python -m pytest -ra -v -s -m "cuda and natten" \
  'tests/layers/test_streamingneighborhoodattention.py::test_real_natten_full_manual_and_streaming_match_everywhere[k3-d2-h2-b2]' \
  tests/layers/test_streamingneighborhoodattention.py::test_two_real_natten_layers_match_and_reset_unique_queries \
  tests/layers/test_natten_fp64_routes.py --tb=short -p no:cacheprovider
```

```sh
LIGHTSTREAM_REQUIRE_NATTEN=1 \
LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1 \
LIGHTSTREAM_NATTEN_DISABLE_TF32=1 \
LIGHTSTREAM_NATTEN_GEMM_ROUTE=on \
  python -m pytest -ra -v -s -m "cuda and natten" \
  'tests/layers/test_streamingneighborhoodattention.py::test_real_natten_full_manual_and_streaming_match_everywhere[k3-d2-h2-b2]' \
  tests/layers/test_streamingneighborhoodattention.py::test_two_real_natten_layers_match_and_reset_unique_queries \
  tests/layers/test_natten_fp64_routes.py --tb=short -p no:cacheprovider
```

One reported run passed all 11 cases with GEMM off. With GEMM on, the five
original cases and their five diagnostic counterparts failed the existing
bounds; the bias control passed. These results are evidence for that setup,
not a blanket verdict on NATTEN or Lightstream. A different build or GPU can
produce different results, and the non-GEMM route may be unavailable.
Preserve the output, exit status, route flags, device and versions for both
runs. A test that only prints a diagnostic is not an equivalence pass.

## Locate a discrepancy

| Symptom | First check |
| --- | --- |
| Preparation rejects a call | Find the FX target in the error. Check its mode, registration and [geometry rule](developer_guide/extensions.md). |
| Cache rejected after changing a layer | Compare the tile, model fingerprint and provider version. Ordinary preparation can regenerate stale data. Use `cache_only=True` to require a compatible plan. See [migration](modules/preparation.md#migrate-a-measured-cache). |
| Gap or repeated strip at the far edge | Check height and width against `required_input_alignment`. Compare the shifted origin, reliable crop and first unclaimed output in the [worked CNN](concepts/cnn_walkthrough.md). |
| Forward agrees and backward differs | Hold the mask, upstream gradient and model state fixed. Check that each output has one owner and that a shared input receives every contribution. |
| A second forward finds an active traversal | Finish backward or release the abandoned image with `engine.release_slide_state()`. Clear partial gradients after a failed replay. See the [engine lifecycle](architecture/index.md). |

The small FP64 fixtures allow `1e-11 + 1e-9 * abs(reference)` per element. Check structure, missing gradients, shapes, dtypes and finite values first. Find the largest error divided by its allowance and compare its location with seams and corners. For a weight near cancellation, inspect individual products and their accurately summed total. Keep the failing comparison and its tolerance while diagnosing the difference. See the [FP64 procedure](https://github.com/DIAGNijmegen/lightstream/blob/refactor/tests/README.md#fp64-verification).

## Trace a test across revisions

The [historical inventory](https://github.com/DIAGNijmegen/lightstream/blob/refactor/planning/refactor/test-inventory.md) records 267 test definitions in 37 files. Follow a name into the [coverage map](https://github.com/DIAGNijmegen/lightstream/blob/refactor/tests/coverage-map.md) to find its successor and the reason for a replacement. Parametrization, import exclusions and device markers affect collected counts. Consult the [test guide](https://github.com/DIAGNijmegen/lightstream/blob/refactor/tests/README.md) for active suites. Replace `refactor` in the repository URLs with your checkout SHA to pin the evidence.

Report the commit, selector, device, versions, pass and skip counts, and first failing case with its image and tile dimensions. Include the failing coordinate and a short diagnostic. Keep missing prerequisites separate from observed failures. See [contributing](developer_guide/contributing.md) for documentation checks.
