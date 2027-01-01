# Test guide

Tests are grouped by the part of Lightstream they exercise:

- `engine/`: tiling, output assembly, saliency, and reducer integration.
- `layers/`: specialized layers, restoration, and neighborhood attention.
- `reducers/`: formulas, adapters, masks, and replay.
- `models/`: model constructors and variants.
- `modules/`: public preparation, caches, and distributed coordination.
- `test_gradient_comparison_examples.py`: example gradient diagnostics.

The [comparison runner](../examples/tiling/README.md) shares diagnostic window reporting across the CNN and ResNet examples. The data-only case checks dense crops, a shifted last row and a reduced output. The CUDA cases exercise replay and gradients. See [the owner commands](../MANUAL_CHECKS.md#example-gradient-diagnostics).

Engine integration tests now use the `test_streaming_engine_` prefix in place of `test_scnn_`; their assertions and device markers are unchanged. The baseline inventory retains historical names. Use the current selectors in the coverage map and revision guide.

The historical [baseline inventory](../planning/refactor/test-inventory.md) records 267 named definitions in 37 files before parametrization. The [coverage map](coverage-map.md) links each definition to its current selector or retirement reason. A definition can generate multiple cases; optional imports can prevent collection. Read the map when a test moves or an assertion about removed measurement machinery is replaced.

Stephan owns collection and execution except for the [explicitly authorized Sol listener](../planning/refactor/interactive-gpu.md). Use exact selections from the [revision guide](../MANUAL_CHECKS.md). Record skipped or unavailable checks separately.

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

[Public preparation and cache reuse](../MANUAL_CHECKS.md#public-preparation-and-cache-reuse) runs symbolic setup, rollback, defensive cache handling and CLI validation. [Two-rank preparation](../MANUAL_CHECKS.md#two-rank-preparation-on-data-only) uses two time-bounded Gloo workers. [Public CUDA output shapes](../MANUAL_CHECKS.md#public-cache-output-on-cuda) separates single-device shapes from dual-device prediction. The marked CUDA prediction requires its own opt-in. No optional attention backend is required. The exact owner counts appear in the revision guide.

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

See [engine composition and supported imports](../MANUAL_CHECKS.md#engine-composition-and-supported-imports) for lazy engine resolution, shared state and restoration.

See [specialized layers](../MANUAL_CHECKS.md#specialized-layers) for operator geometry and explicit device selection for layer controls.

See [public preparation and rollback](../MANUAL_CHECKS.md#public-preparation-and-rollback) for transactional public preparation, callbacks and distributed failure handling.

See [whole image parity](../MANUAL_CHECKS.md#whole-image-parity) for ownership, optimizer movement and full input gradients at shifted edges.

See [analytical setup after probe retirement](../MANUAL_CHECKS.md#analytical-setup-after-probe-retirement) for direct and public analytical setup, cold and strict cache ownership, removed helper diagnostics.

## Generated API references

`python -m pytest -ra -m cpu_safe tests/test_documentation_references.py` uses PyYAML from the test extra to check the static discovery options in `mkdocs.yml`, the package markers and API declarations. The project root stays in `paths` and `allow_inspection` belongs under the Python `options` block. It reads files without importing the library. Expect one pass. Then use [the strict site check](../MANUAL_CHECKS.md#check-api-discovery-on-a-laptop) to diagnose generator and rendering problems.

## Device selection (T03)

Stephan runs each selection from the repository root. Start with the [environment and device checks](../MANUAL_CHECKS.md). Run one selection at a time. Stop if CUDA preflight fails, a requested backend is missing or a case would run a network on CPU. Record the revision, environment, case IDs and skip reasons. A deselected case supplies no runtime evidence.

The [coverage map](coverage-map.md#owner-selectors) lists 267 historical definitions and their current device groups. For one current case append its full pytest node to the matching selector. Select parametrized definitions by their common name to cover all variants. The map counts functions. The examples below count generated cases by source inspection.

### Data and symbolic preparation

`cpu_safe` selects fixed tensors, metadata, diagnostics and symbolic planning. Named attention constructors use meta tensors and reject module calls and backend loading. The default excludes the optional model variants file during collection. Its backend imports are also guarded inside the CUDA fixture. Unclassified items receive the `legacy` tag and require a device audit before use.

```sh
python -m pytest -ra -m cpu_safe tests
python -m pytest -ra -m cpu_safe tests/test_gradient_comparison_examples.py
```

The focused command selects two cases. One checks the missing bias and the verbose weight report. The other maps synthetic normalization names while excluding the classifier, checks complete, missing and unequal gradients, reshapes a 1×1 projection to a matrix and verifies an SGD update of −0.125 per component. It uses fixed tensors without a neural forward or optional backend. A failure identifies a diagnostic, layout or update regression.

For two-rank symbolic setup, use the [Gloo preflight](../MANUAL_CHECKS.md#two-rank-preparation-on-data-only) and set `LIGHTSTREAM_RUN_GLOO=1` for just this command.

```sh
python -m pytest -ra -m cpu_safe tests/modules/test_streaming_module_gloo.py
```

Eight data-only cases check synchronized failures and cache ownership. A hang or asymmetric error suggests divergent rank behavior. The [separate prediction case](../MANUAL_CHECKS.md#public-cache-output-on-cuda) requires two visible CUDA devices, Gloo, Lightning and the same opt-in.

### CUDA comparisons

After [CUDA preflight](../MANUAL_CHECKS.md#3-cuda-engine-check), use the exact paths below. The first command checks two runner configurations and two real FP64 engines. A tensor or masked tuple should produce zero error in the runner double. Real tensor and masked heads must agree with untiled outputs, weight and input gradients. The mask excludes the first three rows. The square in the second head uses a private pointwise method rule.

```sh
python -m pytest -ra -m "cuda and not cuda_integration and not natten" tests/test_gradient_comparison_examples.py
python -m pytest -ra -m "cuda and cuda_integration and not natten" tests/models/test_saliency.py
```

The second command needs room for a 3520 × 3520 FP64 TestNet image with 960-pixel tiles and the untiled backward graph. Its private registry describes the stateless tanh branch in the diagnostic fixture. Raw saliency must match the exact reference support and values within `rtol=1e-7` and `atol=1e-9`. The analytical crop must preserve every nonzero tile contribution and match the raw map exactly. A separate control applies the historical crop to the same tile origins and identifies an unwritten 24-column strip at the first interior seam. Check that the reference gradient exceeds tolerance there and compare ownership write counts with the cropped counts. Require a discrepancy beyond the original tolerance at a site with a lost contribution. The same pixel can keep a nonzero gradient from a previous tile.

For each axis the three blocks of two valid 3 × 3 convolutions and a 2 × 2 pool give an eight-pixel step and a 36-pixel receptive field. The 116th output starts at 920 and ends at 956 exclusive. The first convolution produces 958 positions, of which 954 contribute. Crop four trailing positions on interior edges only. The last tile starts at 2560 and reaches input index 3515, also the last possible input for the untiled 436-position output.

For the ordinary layer selection expect 64 CUDA cases by source count. The [shifted residual comparison](layers/test_streamingmerge.py) keeps the native FP32 gradient check and a separate FP64 reference. Both need CUDA. See the [owner guide](../MANUAL_CHECKS.md#specialized-layers-on-cuda) for the focused command and what to record. The pointwise guard uses metadata alone.

The [three CUDA gradient cases](../MANUAL_CHECKS.md#specialized-layers-on-cuda) separate output ownership from local differentiation. The 1 × 1 projection has a direct matrix transpose control. The mean-pooling control uses the same fixed divisor in two storage layouts. A passing forward comparison alone leaves the gradient contract open. The shifted normalization case scopes full FP32 precision to both pointwise paths. The NHWC stand-in materializes NCHW before pooling because the channels-last backward failed independently on the owner’s GPU. Both FP32 input gradients also face the independent window check.

The [private extension CUDA replay](../MANUAL_CHECKS.md#public-contracts-on-cuda) samples alternate rows and columns after projection. A full input step can cross unused convolution positions. Check the masked sum and all input and parameter derivatives against the native graph on all three grids.

Use the [specialized layer selections](../MANUAL_CHECKS.md#specialized-layers-on-cuda) for BF16, compiled execution and attention. Keep precision and compilation results separate. The [engine guide](../MANUAL_CHECKS.md#3-cuda-engine-check) lists shifted tiles, architecture parity, reducers, replay and shared gradients.

For [CUDA reducer parity](../MANUAL_CHECKS.md#reducer-parity-on-cuda), check grid placement independently of the numerical oracle. A shifted final row can coincide with a disjoint final column. The raw attention map has shape N × H × W and the reducer sees N × 1 × H × W.

### Optional CUDA attention

Stephan runs this group on a CUDA host with compatible PyTorch, timm and the pinned NATTEN 0.17.5 Blackwell build after the backend checks in the [owner guide](../MANUAL_CHECKS.md). Set `LIGHTSTREAM_REQUIRE_NATTEN=1` only for the selected command. Missing CUDA or an import failure after opt-in fails the check. Without the opt-in the six cases skip.

```sh
python -m pytest -ra -m "cuda and natten and cuda_integration" tests/models/test_streaming_nat_variants.py
```

Each of the two synthetic variants checks NHWC/NCHW configuration, rejection of unavailable pretrained weights and strict checkpoint restoration. Identical 224 × 224 inputs must give identical CUDA predictions. A mismatch points to configuration, key transfer or backend behavior. The [real backend smoke and parity checks](../MANUAL_CHECKS.md) exercise hooks and gradients separately.

For diagnosing real-NATTEN parity failures in `tests/layers/test_streamingneighborhoodattention.py`, compare the same selected cases with the default precision policy and with `LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1`. The opt-in temporarily selects IEEE FP32 matmul and cuDNN convolution for each NATTEN test and restores the previous settings. It does not change tolerances or establish that a remaining error is numerical. Failure messages include mismatch counts, the maximum-error location and values, and the active precision settings. Preserve both logs for comparison.

For a bounded first-divergence trace, also set `LIGHTSTREAM_NATTEN_TRACE=1` and run the selected manual or two-layer parity cases with `-s`. The trace uses independent model copies, reports owned-query QKV, attention projection input, projection output and layer output in execution order, and compares each tile's input and parameter VJP against a full-frame VJP restricted to the same queries. It also compares sums and the actual streaming backward with the full-frame and manual results. `first` is the first mismatching owned-query origin; `max_index` is local to the compared tensor. The trace is observational and the original assertions remain active.

For the undilated single-layer case, `LIGHTSTREAM_NATTEN_FP64_REFERENCE=1` reports `NATTEN_FP64` comparisons against an explicit PyTorch FP64 neighborhood implementation, including shifted boundary windows and relative-position bias. It compares both full and manual-tile values and gradients, and checks the FP64 full and tiled paths against each other. This reference supports only dilation 1. Run its boundary-window control first; the trace reports discrepancies but does not replace the original assertions.

The bounded checks in `tests/layers/test_natten_differential_diagnostics.py` validate asymmetric relative-position bias and compare QKV, logits, softmax and weighted values with explicit FP64 math. They report the NATTEN backend route and its separate TF32 setting. The two-layer diagnostic compares each actual replay with ordinary autograd on the same tile and owned gradient, then compares summed parameter gradients. Per-tile accumulated-gradient increments can include FP32 subtraction rounding. These are observational checks; retain the original parity tests and tolerances.

The controlled `tests/layers/test_natten_weighted_value_diagnostic.py` check feeds identical weights and values to NATTEN and explicit FP32/FP64 weighted sums. It reports softmax and projection separately, compares shared full-image and tile queries, and tests NATTEN TF32 off and on when supported. The original NATTEN TF32 setting is restored afterward. Diagnostic reports do not replace the original parity assertions.

For the real-NATTEN parity cases in `tests/layers/test_streamingneighborhoodattention.py`, set `LIGHTSTREAM_NATTEN_DISABLE_TF32=1` to disable NATTEN GEMM TF32 per test and restore the previous setting even after a failure. Combine it with `LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1` to scope both NATTEN and PyTorch precision policies. Run with `-s` to record the active NATTEN setting. Neither option changes parity tolerances.

For backend-route comparisons in the real-NATTEN parity tests, set `LIGHTSTREAM_NATTEN_GEMM_ROUTE=on` or `off`; the previous NATTEN GEMM setting is restored after each test. Combine this with the NATTEN TF32 and PyTorch IEEE controls, and record `NATTEN_ROUTE` and `NATTEN_DETAIL` output. The bounded FP64 oracle in `tests/layers/test_natten_fp64_routes.py` explicitly indexes dilation residues and compares full and tiled outputs and gradients, including first-layer parameters. Its exact asymmetric-bias control must pass before interpreting the oracle. Some hardware or NATTEN builds may not support the non-GEMM route; report such failures rather than treating them as parity results.

For GEMM-on accuracy evidence, use [the owner budget procedure](../MANUAL_CHECKS.md#establish-a-separate-gemm-on-accuracy-budget). The separate `test_natten_gemm_accuracy.py` selection compares FP32 full-frame and streamed outputs, input gradients and named parameter gradients against an explicit FP64 reference and each other across seven configurations and two seeds. Without an owner-supplied budget, each completed case reports REVIEW and is marked skipped: it is not a numerical pass. With an explicit JSON budget, the new suite enforces its stated limits; it does not change the existing strict tolerances or erase their failures. A budget needs evidence for the hardware and workloads to which it will apply.

### Examples and reports

The shared gradient CLI resolves `auto` to CPU if CUDA is unavailable. For owner diagnostics use explicit `--device cuda` after preflight. The example scripts can build a network before transferring it. Optional reference attention requires the separate compatible backend. The fixed-tensor checks above import reporting helpers without invoking the model runner.

**Runtime unverified — owner-run.**
