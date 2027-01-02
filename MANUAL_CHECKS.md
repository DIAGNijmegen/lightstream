# Running Lightstream checks yourself

Stephan runs these commands manually. Sol and Terra write tests and review code. Pending runs do not block implementation. **Never run neural networks on CPU, including NATTEN.** Use the exact test IDs below. Stop if a command fails or a required GPU is missing.

## Which checks should I run?

The GPU listener is offline. Stephan owns every check and numerical decision. Record the revision and results in [the tracker](https://github.com/DIAGNijmegen/lightstream/issues/373). Five NATTEN discrepancies remain open, one dilated case and four two-layer cases. See [the diagnostic procedure](#investigate-the-five-attention-parity-failures) for the separate owner investigation.

For manual multi-size comparisons on a configured GPU, do the section 3 preflight first. Use a revision missing this evidence and record any earlier result separately.

```sh
python -m pytest -ra -m cuda --maxfail=3 tests/equivalence/test_tile_matrix.py
```

Expect 24 parametrized items covering 30 image and tile combinations across the three families. See [FP64 verification](tests/README.md#fp64-verification). A numerical failure remains open even when the probe suggests reduction order. Report the first failing case, exact revision and short diagnostic using section 6.

| When | Section | Evidence |
|---|---|---|
| Quick check on a laptop | 1–2 | Installation, registry behavior and planning links |
| Engine or gradient changes | 3 | CUDA precision and backward replay |
| Attention changes | 4 | Real NATTEN forward, gradients and optimizer step on CUDA |
| Packaging or documentation changes | 5 | Wheel, source archive and strict MkDocs site |
| Reporting back to Sol | 6 | Revision, commands, results and failures |

Use the guide from the same commit as the code you check. Sol maintains these instructions [during integration](planning/refactor/orchestration.md#keeping-manual-checks-current). See the [test guide](tests/README.md) for scope and the [coverage map](tests/coverage-map.md) for moved or retired tests. If a selector no longer matches, give Sol the SHA and test ID. Do not broaden the selection to work around it.

## When to check the refactor

Start with sections 1 and 2 now. After each checkpoint below, Sol sends a short note in chat and records it in [#373](https://github.com/DIAGNijmegen/lightstream/issues/373). Use the integrated commit in that note, even if the branch has advanced. These are reminders for Stephan. Agents continue without waiting.

1. In your separate checks checkout, save any edits, then run `git fetch origin refactor`, `git switch --detach <SHA>` and `git rev-parse HEAD`. Replace `<SHA>` with the full commit from the checkpoint. Confirm the printed SHA matches. Use that revision's guide and environment.
2. Run the smallest check Sol lists for the affected behavior. For a model, first do the CUDA preflight in section 3. If the selection is missing or could run a model on CPU, report a gap and skip it. The table describes goals. Sol adds actual selectors as tests land.
3. Use section 6 to report the result. Keep the last passing SHA for each check in #373. If several reminders accumulated, start with the latest revision covering the same behavior and list earlier runs as unverified. A later pass does not prove an earlier commit passed.

| After integration | What to check | What would indicate a regression |
|---|---|---|
| T03 | Review default collection and explicit GPU selection using Sol's updated instructions | A model can execute on CPU, a GPU selection is empty or a backend silently skips |
| T09 | Registry isolation, built-in defaults and one external registration | A custom rule leaks between registries or overrides unrelated defaults |
| **T19** | Hand-derived borders, output sizes and dependencies on rectangular inputs with a shifted last tile | A one-pixel error, missing coverage or duplicate ownership |
| **T22 and T23** | First check cold, warm and stale preparation, then repeat through public callers after activation | A stale plan is reused, a real probe runs or tile counts unexpectedly change |
| T29 and T30 | Installation, rollback, optimizer references, callback order and cleanup | Changed parameter identity or state leaking into the next image |
| **T33 and T35** | Compare full and streamed outputs, input and parameter gradients on GPU, then repeat after engine cleanup | Seams, missing gradients, excess error or incorrect structured outputs |
| T40 | Specialized layers and model parity, including section 4 where supported | Backend mismatch or divergence after an optimizer step |
| T46 | Strict docs build and links to examples, section 5 | Build errors, stale imports or broken instructions |
| **T47** | Repeat the last passing geometry, cache and replay cases after legacy removal | A missing import, changed tile layout or parity failure |
| T48 | Review the final report, rerun affected checks and build artifacts | An unexplained failure or an unverified claim presented as passing |
| E12 supplement | Start with the [integration checkpoint](#integration-checkpoint), then [registry and strict reuse](#public-preparation-and-cache-reuse). After CUDA preflight check [factory preparation](#factory-preparation-on-cuda) and [layer conversion](#reference-conversion-on-cuda). | A missing registered leaf, changed optimizer identity, or a numerical pass without a criterion |

If time is limited, prioritize the bold rows. Ask Sol for a small reproducer at the first discrepancy. Use the same input, seed, device, model settings and precision on the suspect revision and the last passing revision where compatible. A missing dependency or skipped case is a coverage gap, not evidence of a mathematical error.

### What about GitHub Actions?

[The workflow](.github/workflows/run_test.yaml) excludes PRs targeting `refactor`. For other PR targets, the Python 3.12 job selects reviewed non-model cases. The real NATTEN job requires a manual dispatch with `run_natten` enabled on a compatible self-hosted GPU runner. The local commands below work independently of Actions.

Avoid unrestricted selections. Some legacy tests still create models on CPU even with CUDA visible. The NATTEN environment flag checks backend availability. Section 4 also verifies CUDA placement.

## Integration checkpoint

Use the [E12 supplement](planning/refactor/verification.md#e12-evidence-supplement) and the earlier [integration report](planning/refactor/verification.md) to compare the historical receipts with the exact revision in [the tracker](https://github.com/DIAGNijmegen/lightstream/issues/373). On a laptop with the installed test environment, use the separate checkout in section 1. Confirm `git rev-parse HEAD` matches the checkpoint before reporting results.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_live_planning_data.py::test_bind_image_preserves_head_order_and_snaps_each_axis tests/engine/test_live_planning_data.py::test_output_sizes_use_the_actual_stride_provider tests/layers/test_streamingneighborhoodattention.py::test_dilated_fixture_residue_envelope_and_shifted_final_crop tests/test_gradient_comparison_examples.py
```

Expect fifteen passes and four CUDA deselections. The first three cases check both tile steps, output sizes and the shifted final crop. The twelve metadata cases check verdicts, invalid tensors, input wrappers, strict tolerance failures, missing gradients, name mapping, a synthetic optimizer step, disconnected heads, three accumulator configurations and default gate registration. Stop on a missing selector or a device error. The three planner cases last passed at [the T35 follow-up](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8120904761). Keep that earlier result tied to its revision.

For a larger check, use section 5 for artifacts, the strict site and three data examples. Sections 3 and 4 require owner hardware. Record model parity, documentation and timing separately.

## 1. Prepare a separate checkout

Keep Sol's working directory untouched. From an existing clone, run this once per machine. Choose a new directory if the example path already exists.

```sh
git fetch origin refactor
git worktree add --detach ../lightstream-checks origin/refactor
cd ../lightstream-checks
git rev-parse HEAD
git status --short
```

For later runs in the checks checkout, inspect `git status --short` first. Preserve any local edits. Fetch again and use `git switch --detach origin/refactor` for the latest integrated version, or `git switch --detach <commit-SHA>` with the actual SHA from Sol. Record the SHA before running anything.

If collection reports an import of `graph_cache` or `minimum_square_tile` from `tests/geometry/test_legacy_minimum.py`, check the checkout revision and run `git status --short --ignored --untracked-files=all -- tests/geometry/test_legacy_minimum.py` and `git ls-files -- tests/geometry/test_legacy_minimum.py`. C06 retired those imports and deleted that test. On a revision containing C06, a remaining untracked or ignored copy can still be collected by pytest. Inspect and preserve any local work before removing or moving that leftover file outside the checkout. If Git lists the file as tracked, synchronize the checkout and guide to the intended revision instead. Then rerun the original command. The current replacement coverage is under [Reverse geometry and alignment](#reverse-geometry-and-alignment).

Run all remaining commands from the **checks checkout root**. Use Python 3.12 if available. The examples below assume the activated environment's interpreter is named `python`.

**Windows PowerShell**

Use the interpreter that works in this terminal. Python 3.11 is supported. If the Windows launcher is installed, you can use `py -3.12` to select an installed Python 3.12.

```powershell
python --version
python -m venv ..\lightstream-checks-venv
..\lightstream-checks-venv\Scripts\Activate.ps1
```

If creation fails, stop and check the first error. If PowerShell blocks activation, use the interpreter directly for setup and later checks. With this option, skip the shared installation block further down.

```powershell
$checksPython = '..\lightstream-checks-venv\Scripts\python.exe'
& $checksPython -m pip install -e '.[test]'
& $checksPython -m pip check
```

In this terminal replace the initial `python` on each command with `& $checksPython`. For example, `& $checksPython -m pytest -ra -m cpu_safe tests/extensions/test_extension_registry.py` should report six passes. Complete device setup first if you will use CUDA.

**Linux / Bash**

```bash
python3.12 -m venv ../lightstream-checks-venv
source ../lightstream-checks-venv/bin/activate
```

Create the environment once. Reactivate it in each new terminal. On a GPU machine use a CUDA-enabled PyTorch build compatible with your driver before installing Lightstream. For NATTEN use the separate setup in section 4.

```sh
python --version
python -m pip install -e '.[test]'
python -m pip check
```

## 2. Quick non-model checks

Run the registry, structured output and marker controls on an workstation with the general environment. The FX case constructs a graph from nodes without a model forward. The validator checks the handoff files and their original dependency graph.

```sh
python -m pytest -ra -m cpu_safe tests/preparation/test_registry.py tests/engine/test_shared_outputs.py tests/test_device_selection.py
python planning/refactor/validate.py
```

Expect 16 passes (11 registry, 3 traversal and 2 selector cases) plus the validator summary. The output checks include sorted nested paths, a root tensor and a symbolic mixed head. The graph uses FX nodes with no network forward.

### Planning and model geometry without a forward pass

From the same checkout, check the last row and column of a shifted grid and the common step across heads.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_live_planning_data.py tests/engine/test_static_model_geometry.py -p no:cacheprovider
python -m pytest -ra -v -m cpu_safe tests/preparation/test_cache.py::test_data_round_trip_rebinds_sizes_and_rejects_stale_identity -p no:cacheprovider
```

Expect 15 passes across the two files. Eight cover planning. At INFO the diagnostic helpers should make zero traversals. At DEBUG each should list the same two origins in replay order. For a shifted final origin of (5, 5), the stride-two head must start at (2, 2). The valid output window can overlap a preceding tile. Inspect final ownership separately. The static boundary pins analytical schema 3. The 25 × 31 image has nine origins and ends at (14, 18). The joint step is (12, 12) even when the smallest allowed span is 18. A gap at the edge, a step of 18 or an unexpected output size points to a planning regression. These cases use dimensions and stored geometry. They do not measure streamed gradients. The separate cache case should pass once. It checks that a new plan rebinds and that the decoder rejects a version 2 header. A stale saved plan needs regeneration before strict reuse. Disabling the pytest cache lets you run this group on a read-only checkout.

For the T35 image-binding regression first run the focused selection below. It uses shape metadata and rejects any attention execution.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_live_planning_data.py tests/layers/test_streamingneighborhoodattention.py::test_dilated_fixture_residue_envelope_and_shifted_final_crop -p no:cacheprovider
```

Expect nine passes. Both inspectable windows must follow actual origins on the shorter final tile. A rejected step keyword blocks image traversal before the first tile. Verify that row and column steps stay distinct and the shifted attention crop reaches (9, 10). For the private dilation-two fixture, three taps need six positions to cover both residues. The 9 by 11 grid should lose two positions per side and allow a 5 by 7 step. An error requiring unit dilation during private preparation points to the wrong sizing rule. The built-in provider must continue to reject dilation two. This selection uses metadata only and needs no GPU or attention backend.

Seven geometry cases check call-site identity, cache compatibility, the analytical import boundary and snapshots of output structure and lost borders. Mutating the original top border from 1 to 7 must leave the saved border at 1. Treat the stored border as read-only. Reuse across image sizes is scheduled for T18.

### Specialized layer conversion

```sh
python -m pytest -ra -v -m cpu_safe tests/layers/test_layer_contract.py
```

Expect 3 passes and no skips. The wrapper should round-trip with the same parameter and buffer objects, preserve evaluation mode and expose no unused lifecycle callbacks. A fresh parameter breaks existing optimizer references. These checks inspect objects without a model forward. Specialized gradients still need GPU parity coverage.

### Tile ownership and mask placement

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_output_assembly_data.py tests/reducers/test_reducer_spatial_memory.py::test_prepared_masks_are_shared_by_equivalent_heads
```

Expect nine passes. Eight cases use tensors and stand-ins. One case checks mask identity without calling a network. An odd 9 × 13 image should assign each of the 24 replay entries once. The last 2 × 3 head starts at (2, 3). A missing or repeated 23 points to the shifted edge. Equivalent grids should share one prepared mask. Different grids need separate masks. See [backward replay on CUDA](#backward-replay-on-cuda) for mean gradients. The [reducer matrix](#reducer-parity-on-cuda) covers additional pooling and mask domains.

### Callback order and cleanup

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_lifecycle_data.py
```

Expect eight passes using stand-ins. Replay should retain x = 3 after the source box moves to 99. Look for an unexpected end callback after a failed start, cleanup out of reverse order, or a cleanup error hiding the original exception. These checks cover bindings in isolation. Use the forward lifetime checks below for the engine.

### Local operator geometry

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_operator_contract.py
```

Expect 3 passes and no skips. A shared scaling rule should report (20, 42) and (40, 14) for the same 10 × 14 input and retain the first result. Each spatial operand receives one request even when repeated. A scalar receives none. A broken argument binding must name the operator, call site and remedy. These controls use grid metadata without FX or a model.

### Window geometry

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_window_contract.py
```

Expect five passes with metadata alone. Two even windows with opposing half-cell offsets must cancel. Three padded convolutions should reduce the valid width from 32 to 30, 28 and 26. Replay should recover a border of zero on the input. A shifted origin or a one-position error on just one side indicates an alignment or rounding regression.

### Pointwise geometry

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_pointwise_contract.py
```

Expect nine passes with grid metadata only. An activation should keep all grid fields. A trailing linear projection changes only the channel count. Training dropout, missing evaluation statistics and normalization over spatial axes should be rejected at the call site. The fixed geometry group omits these cases.

### Interpolation geometry

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_interpolation_contract.py
```

Expect 13 passes with grid metadata. At scale two, output index six first reads input two for bilinear and three for nearest. Missing overlap would lose contributions during replay. A duplicate input must identify its call site. The fixed geometry group excludes this file. End-to-end FP64 replay still needs separate CUDA evidence.

### Attention borders

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_attention_contract.py
```

Expect six passes with metadata only. A 3 by 5 neighborhood on a 12 by 16 grid keeps the same dimensions. At the top left the window must still cover rows 0 through 2 and columns 0 through 4. A shortened window could drop edge gradients. This check needs no backend. NATTEN remains deferred.

### Structural geometry

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_structural_contract.py
```

Expect seven passes with metadata. Check the even-pool decoder skip in both operand orders. Branch losses (1, 2, 3, 1) and (3, 1, 2, 4) should combine to (3, 2, 3, 4). Repeated inputs get a single dependency. A trailing four-channel normalization works after a layout change. Accepting a spatial-axis normalization points to an axis error. Use this file separately from the fixed geometry group.

### Convolution windows

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_convolution_contract.py
```

Expect 15 metadata passes. A 17 by 23 grid gives 8 by 8 at grid stride (4, 9) and doubled origin (3, -1). The retained input borders are (1, 4, 4, 6). An empty valid interior must name the call and report its grid dimensions. The fixed geometry group omits this provider. T09 and propagation will connect it to live CUDA execution.

### Pooling windows

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_pooling_contract.py
```

Expect 15 metadata passes. A 9 by 11 grid with a 2 by 3 window and default stride should give 4 by 3. Check for discarded input borders (2, 0, 1, 5) in the uneven case. Returning indices or accepting a zero stride indicates missing validation. Pool-specific FP64 model coverage is still open. The geometry group omits this file.

### Symbolic call binding

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_trace_contract.py
```

Expect 15 passes. FX uses symbolic placeholders and reads module metadata. No tensor reaches a model. A repeated call should retain two sites, and the same tensor used twice should keep both references. A mask sent as data, a shared installed layer or an intermediate reducer should fail before installation. This file is outside the fixed geometry list.

### Attention conversion

```sh
python -m pytest -ra -v -m cpu_safe tests/layers/test_attention_layer_contract.py
```

Expect three metadata passes. The shared projection should stay in evaluation mode even when the wrapper is training. Mutating the first tile must leave its saved coordinates intact. A second pass starts with a cleared cursor. This stand-in needs no attention backend. Real CUDA attention remains outside the fixed groups and deferred to section 4.

### Normalization and scaling

```sh
python -m pytest -ra -v -m cpu_safe tests/layers/test_normalization_contract.py
```

Expect 16 passes from object inspection. Restoring one of two wrappers must leave the shared child bound until both are restored. A training wrapper can contain an evaluation child. Check hook removal after restoration and the original parameter, state keys and scale references. Verify the four child hook types survive installation. A custom child with an overridden forward must fail before replacement.

### Registry isolation

```sh
python -m pytest -ra -v -m cpu_safe tests/extensions/test_extension_registry.py
```

Expect six passes with no skips. Two fresh interpreters check both import orders. Registering a replacement must leave other registries alone. A three-channel scale should reshape to (1, 3, 1, 1), and an unresolved size keyword must raise an error. This selector uses FX proxies without actual tensor inference. The listener omits the extension file.

### Convolution identity

```sh
python -m pytest -ra -v -m cpu_safe tests/layers/test_convolution_installation.py
```

Expect six metadata passes. A standalone convolution must keep the optimizer parameter, stored gradient, disabled bias and removable hook after restoration. The cursor case tracks horizontal and vertical gaps and shifted overlap. The ownership helper must reject a gap. Both installed layers should point to the existing shared weight. A new parameter object, changed frozen flag or lost cursor shows an installation regression. Includes half precision object checks without a forward pass.

### Interpolation installation

```sh
python -m pytest -ra -v -m cpu_safe tests/layers/test_upsampling_contract.py
```

Expect seven metadata passes. A conflicting scale or missing reverse binding should fail before installation. After the round trip, removing the original hook must affect the restored layer. Configure distinct forward and reverse borders for the replay checks.

### Forward grid planning

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_forward_planning_contract.py tests/geometry/test_forward_binding_contract.py -p no:cacheprovider
```

Expect 26 passes and zero skips. Legacy identity providers should carry sampling phase across an aligned skip and reject ambiguous resampling. Grouped heads must retain both output paths. Changing one scale from (2, 3) to (1, 3) should trigger the matching-extents error. A half-pixel origin shift with equal shapes and strides should trigger the grid-alignment error. For a 2 by 3 stride, a 17 by 23 input produces three 9 by 8 payloads. Rebinding the same data to 24 by 31 should give three 12 by 11 payloads. Repeated work, a fourth mask head or lost borders changing on a sibling branch indicates a planning regression. The symbolic fixture rejects real input. Listener coverage excludes these files.

### Reversible installation

```sh
python -m pytest -ra -v -m cpu_safe tests/preparation/test_transaction_contract.py tests/preparation/test_transaction_registry.py tests/preparation/test_transaction_reducer_groups.py tests/layers/test_attention_layer_contract.py::test_conversion_preserves_root_registrations_and_removable_hooks
```

Expect 20 passes before any eager model call. An injected second conversion failure must restore both aliases, the tied parameter, its optimizer and gradient, and the original hook handle. Register two reducers in reverse order. The first public reducer must still get (a, b, a), followed by the dense merge and second reducer. A failed constructor must restore the original model and state. Two uses of native addition must retain separate graph identities. Inspect the original reducer and shared layer identities after rollback. The attention stand-in needs no optional backend. The fixed groups omit these exact files.

### Reverse geometry and alignment

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_backward_plan_contract.py tests/geometry/test_alignment_controls.py
```

Expect 25 passes and zero skips. An external call with a different target must fail both backward propagation and finalization. A width of 10 with opposing losses of three leaves a common step of four. Independent heads can each advance seven. A wider head bound must not expand the forward-valid interior, and stricter bounds constrain each side. A one-pixel tile at stride two should fail. A 2 by 2 tile on a 4 by 4 image should end at (2, 2). On a 9 by 11 tile the stride-two point sample yields a 5 by 6 output. For a 24 by 30 image the shifted final origin must be (16, 20). A three by five padded convolution on an 8 by 12 tile leaves a 6 by 8 step. Grouped outputs must agree on their valid interior. A step of zero, an omitted border or a last origin off the lattice signals a regression. The listener geometry group omits these files.

For the public tile-independent API and the retained square report, use FX proxies, meta parameters and static call records only.

```bash
python -m pytest -ra -v -m cpu_safe tests/geometry/test_analysis_entry.py tests/geometry/test_square_minimum.py tests/geometry/test_minimum_evidence.py -p no:cacheprovider
```

Expect 13 passes. Reversing two equally restrictive heads must preserve both size bounds. The grouped resampled example needs 6 by 9 pixels and a square of side 12. For the padded 3 by 5 convolution, reject width 4 before planning. Accept exactly 3 by 5 and produce a 1 by 1 step. A 2560 square must cause just one concrete plan, as must a small valid tile. Warm reuse must rebind the model and reject a swapped rectangle. A 3 by 11 unpadded window with stride (2, 3) needs a square of side 11. Reject a width of 10. Only the origins must follow the stride. The six tiny grid checks compare each side of the minimum with concrete provider geometry. The two independent heads must limit height and width separately. The bilinear skip needs 4 by 4 and its 10 by 12 plan should step by 8 by 10. Expect one rule declaration across all three bindings and a single forward and backward geometry call per valid request. A larger tile must add no probes.

Check the analytical rule and minimum controls on data only.

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_tile_rule_contract.py tests/geometry/test_tile_requirements.py -p no:cacheprovider
```

Expect 34 passes. Malformed bounds must be rejected before propagation. Independent tile multiples of 10 and 6 must produce a minimum square of 30 even when both origins can advance by one. Check that the sizing rules accept cancelling half-cell shifts and reject a shifted skip. A 3 by 5 padded window needs at least 3 by 5 pixels. A stride-two point sample accepts an odd input, while a resampled branch must use its declared period. Look for an error naming the offending call if a provider has no sizing rule.

For registered window, pooling, pointwise, merge, attention and resize sizing rules, inspect metadata only.

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_registered_tile_rules.py -p no:cacheprovider
```

Expect seven passes. The stride-six example with upsampling needs a 12 by 12 input and alignment six. No attention installation or device is needed.

### Analytical cache identity and reuse

```sh
python -m pytest -ra -v -m cpu_safe tests/preparation/test_cache.py tests/preparation/test_cache_fingerprint.py -p no:cacheprovider
```

Expect 31 passes and zero skips. A stateless external activation must reuse a strict plan across registry copies. A changed geometry option must invalidate it. Reject an absent configuration for a dependent operator and reject declarations returning `None`. Symbolic tracing uses metadata only. Both lifted-buffer controls should reuse the strict plan after a new capture or a model copy. A mismatch at `nodes[2]` on those controls blocks evidence for the saliency gate. Changing a real buffer path or dtype must still invalidate the cache. New weights with matching shapes should allow reuse. A stride change, missing running statistics or a different provider version must prevent reuse. A plan copied between different strides must fail validation. A warm hit should use the current size rule without rerunning geometry. The fixed groups omit these tests. T22 introduced private setup. T23 activates it through the public constructor and factory.

The three indexed-buffer cases use metadata only. Inspect geometry before encoding on an independent copy and rebinding to the live model. After a successful or failed trace, the original model must keep its own attributes and module identities. A matching fresh trace must accept the strict plan. A changed graph must still fail validation.

### Atomic cache storage

```sh
python -m pytest -ra -v -m cpu_safe tests/modules/test_tile_cache_store.py
```

Expect 22 passes and zero skips in temporary directories. The analytical plan should preserve tuples across a JSON round trip. A failed write or replacement must preserve the previous file and leave no temporary files. A truncated file, malformed legacy metadata and invalid versions should miss. Permission and device failures must propagate. A distributed launch is outside this selection.

### Hand-calculated geometry and external sizing

```sh
python -m pytest -ra -v -m cpu_safe tests/geometry/test_local_controls.py tests/extensions/test_custom_sizing.py
```

Expect four passes and zero skips. The custom square must rebind a fresh provider and reject a changed constraint at the same provider version. For the three padded convolutions, check interior widths 30, 28, 26 and step 26 over [3, 29). The custom extension must add one row and two columns after a cache hit on two different rectangles and discard that padding at interior seams. The window checks use formulas only. No optional backend is needed.

Check the external sizing contract and its cache identity independently.

```sh
python -m pytest -ra -v -m cpu_safe tests/extensions/test_custom_sizing.py tests/extensions/test_sizing_declaration.py -p no:cacheprovider
```

Expect four metadata passes. The original configurations require 5 by 13 and 7 by 9. The constrained provider needs an 8 by 12 rectangle and a smallest square of side 12. Its rebound size rule must reproduce an 8 by 13 output for a 7 by 11 input. A forward-only callback must name the missing rule. The private extension selection in section 3 still needs CUDA.

### Analytical setup and installation

```sh
python -m pytest -ra -v -m cpu_safe tests/preparation/test_analytical_setup.py tests/preparation/test_analytical_binding.py
```

Expect 60 passes without skips. Cold preparation and strict reuse each bind and validate the forward plan once. A configured leaf beside BatchNorm must prepare without a tensor forward. Strict reuse must reject changed leaf configuration and restore BatchNorm on failure. A valid warm hit should skip geometry propagation and both callbacks. A stale plan in normal mode should regenerate. A stale plan in strict mode should fail. Installation and write failures should preserve the original layer identities and cache file. Check both the synthetic root and a child named root. Stop on any attempted measurement or real tensor forward. The default and distributed routes use the same setup now. The distributed launch is a separate opt-in.

### Verbose analytical tile report

After section 1 use this data-only selection. It covers generated and strictly reused plans, inactive output, independent heads and a shared reducer crop.

```sh
python -m pytest -ra -v -m cpu_safe tests/preparation/test_analytical_setup.py -k "verbose_report or report_uses_common_reducer_crop or public_preparation_reports or call_border"
```

Expect ten passes. The two output-stream error cases must preserve the saved plan. For the padded 3 × 5 convolution on an 8 × 11 tile, expect `Lost(top=1, left=2, bottom=1, right=2)` on the output. The safe step is (6, 7) input pixels. Its trailing replay border loses two rows and four columns. Independent heads can limit different axes. A reducer must respect the common crop.

For a focused check of the layer rows, use the same command with `-k call_border`. Expect three passes. The public nested convolution in the wider selection also checks that the original operator name survives installation. On an 8 × 10 grid, a ReLU feeding a 1 × 1 convolution with stride two should have zero forward loss. Its last used row is 6 and last used column is 8, so the backward border is `Lost(top=0, left=0, bottom=1, right=1)`. The convolution itself loses zero positions on its smaller output grid.

For your own cache, pass `verbose=True` to `prepare_streaming` or `StreamingConstructor`. Expect one report on rank zero after successful preparation. The header should distinguish a generated plan from a reused one. With `verbose=False` the report should be absent. In the ConvNeXt gradient example, `--verbose` should show the spatial call rows once between the step summary and tile starts. Look for an early convolution, the MLP Dropout path and the last residual addition. The 18-position head crop in the original report belongs to the last output grid. Compare the values with the [worked example](docs/modules/preparation.md#read-the-tile-report). Report any change in the plan or additional tracing on reuse. A failed strict match must still raise its original error.

### Public preparation and cache reuse

```sh
python -m pytest -ra -v -m cpu_safe tests/preparation/test_analytical_setup.py tests/engine/test_constructor_failure_restore.py tests/preparation/test_analytical_cache_api.py tests/modules/test_prepare_streaming.py tests/modules/test_streaming_public_api.py tests/extensions/test_comparison_options.py
```

Expect the selected cases to pass without skips. Reject live provider metadata before installing a fresh plan and reject a malformed saved record even if its digest was recomputed. With unchanged bindings a new plan should trace, bind, fingerprint and derive requirements once, without decoding itself. A strict hit must capture the current graph and validate the supplied plan. A warm plan must use the current weights and avoid geometry propagation. Cold and stale plans must regenerate once. An invalid cache-only request must fail before installation. Registration, callbacks, gradients and hooks should return to their original state after a failed installation. Option parsing should reject retired comparisons before importing a backend. An edited stride with the same numeric value but a different data type must fail reload. A parameterless model with explicit GPU intent must fail before installation when no device can be inferred.

### Frozen BatchNorm through preparation and replay

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_frozen_batch_norm.py
```

Check mode and parameter flags before and after preparation, warm reuse and rollback. Tracking must be enabled. Missing, negative or nonfinite statistics must fail before installation. Training a parent twice should leave statistics fixed and issue only one warning. A failed installation must restore the original gradient object. A successful one must clear stale affine gradients. The CUDA-only optimizer and replay cases are deselected here.

### Two-rank preparation on data only

Use a separate PowerShell session with Gloo available and the Lightning test dependencies installed. These symbolic workers never run a model on a tensor. Run from the checks root. The timeout covers each pair of processes.

```powershell
$env:LIGHTSTREAM_RUN_GLOO = '1'
try {
    python -m pytest -ra -v -m cpu_safe tests/modules/test_streaming_module_gloo.py
} finally {
    Remove-Item Env:LIGHTSTREAM_RUN_GLOO -ErrorAction SilentlyContinue
}
```

Expect twelve passes with no timeouts. A publication failure must restore stale gradients on both ranks. Reject invalid running statistics on either rank and restore both models. A successful publication should release saved gradients on both peers. Every worker should see each injected error, including strict rejection of stale data. A policy or path mismatch must stop before any file access. Only the primary rank may generate a plan. Peer rejection or publication failure must restore both original models. Missing Gloo or a missing opt-in leaves the result open.

### Forward lifetime and delayed replay

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_forward_lifecycle.py
```

Expect seven passes and six CUDA cases deselected. These controls use shapes and stand-ins. A rejected replay must preserve all four recorded starts. Closing the image must release reducer data even when head discovery fails. See [forward lifetime on CUDA](#forward-lifetime-on-cuda) for the real model.

### Backward replay controls

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_replay_lifecycle.py
```

Expect seven passes and fourteen CUDA cases deselected. A hidden reducer input must keep its empty slot. Malformed structures and extents should fail before replay. Check that a failed reset still allows other cleanup callbacks to run.

### Input gradient capture

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_saliency_lifecycle.py
```

Expect five passes and fifteen CUDA cases deselected. Check the four crop bounds and the repeated registration cycle. Removing the saliency observer should preserve unrelated hooks. See [input gradient capture on CUDA](#input-gradient-capture-on-cuda) for gradient comparisons.

### Reducer masks and shared gradients

```sh
python -m pytest -ra -v -m cpu_safe tests/reducers
```

Expect three passes with 187 GPU cases deselected. One checks mask reuse. Two use synthetic tensors to distinguish a disjoint crop from a misplaced input slot. See [reducer parity on CUDA](#reducer-parity-on-cuda) for independent gradient comparisons.

### Preparing a revision after the import cleanup

Use a fresh process for the supported package imports. Prepare a native module or a zero-argument factory with `prepare_streaming`. Derive the exact rectangular bounds from `analyze_geometry(model)` and the square size from `analysis.minimum_square_tile_size`. The stride constrains the input origins. Use `analysis.tile_multiple` to check the height and width. A rectangular minimum can be narrower than the first valid square.

Old whole-module pickles can refer to removed module paths. In an isolated checkout of their original revision, export the trusted model's state dictionary and record its factory options. Recreate the matching untiled model on this revision and check missing and unexpected keys before streaming. Keep any earlier checkpoint and cache until the new outputs and gradients have been verified. Regenerate analytical plans from the restored model. Record a strict rejection if the checkpoint requires a retired class.

### Engine composition and supported imports

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_engine_composition.py
```

Expect four passes and ten CUDA deselections. Resolve the engine once via its package export first and once from its implementation first. Verify that import is lazy, the two names resolve to one class and both replay helpers share one image record. A stale dependency on a deleted path, an unexpected eager network call or a missing output diagnostic needs investigation. These cases use imports, metadata and synthetic buffers. Check [engine composition on CUDA](#engine-composition-on-cuda) for real forward and backward calls.

### Specialized layers

```sh
python -m pytest -ra -v -m cpu_safe tests/layers
```

Expect every selected case to pass with no skips. For the route controls alone, use the following metadata selection. It checks dilated windows and restoration of the previous route after success and exceptions.

```sh
python -m pytest -ra -v -m cpu_safe tests/layers/test_natten_fp64_routes.py::test_fp64_reference_dilated_boundary_windows tests/layers/test_streamingneighborhoodattention.py::test_natten_gemm_diagnostic_restores_previous_setting
```

Expect five passes. Stephan observed 76 passes and one failure at T47 before the signature correction. The original owner result of 66 passes and 97 deselections applies at T40. These cases use data, hooks, metadata and synthetic masks. The architecture stand-ins reject neural calls and need no optional attention installation. See [specialized layers on CUDA](#specialized-layers-on-cuda) for model parity, compilation and lower precision.

### Public preparation and rollback

```sh
python -m pytest -ra -v -m cpu_safe tests/modules/test_prepare_streaming.py tests/modules/test_streaming_public_api.py
```

Expect 13 passes and 15 CUDA cases deselected. A rejected cache or provider must leave the original registrations intact for a corrected retry. For the wider [preparation selection](#public-preparation-and-cache-reuse), include the constructor and extension controls. Distributed cases keep their own opt-in. Use the existing test environment with Lightning, timm, torchvision and Matplotlib (Agg).

### Whole image parity

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_output_structure_forward_backward.py tests/engine/test_reducer_masks.py tests/engine/test_saliency.py tests/equivalence/test_diagnostics.py
```

Expect 23 passes. These cases use synthetic data and image coordinates. The diagnostics should identify a missing named gradient, a divergent entry and a site moved despite equal totals. The separately listed [CUDA group](#engine-and-model-parity-on-cuda) exercises neural networks.

For a small overlap control use data only. Expect six passes. Capture must use the original tile coordinates even if the caller moves the box. A failed capture must clear the probe and leave the map intact. When the second tile supplies the only nonzero contribution, ownership must lose support. When both tiles contribute, the first value can survive while the sum is wrong.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_saliency.py -p no:cacheprovider
```

### Analytical setup after probe retirement

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_engine_composition.py tests/engine/test_engine_config_cache.py tests/modules/test_tile_cache_store.py tests/preparation/test_analytical_setup.py
```

Expect 64 passes and 13 deselections. Stephan reported 60 passes and two failures at T47 before the fixture corrections. Verify the public import aliases, a bound plan and an unmodified model after restoration. A normal call regenerates stale data. Strict preparation must stop before layer replacement or file publication. A removed internal hook import or a mismatched cache shape signals a regression.

```sh
python -m pytest -ra -v -m cpu_safe tests/models/test_streaming_nat_constructor.py
```

Expect two passes without the optional attention backend. The two constructor cases inspect shapes on the meta device and reject any neural call. An eager dependency import is a regression. See [analytical preparation on CUDA](#analytical-only-preparation-on-cuda) for the model checks.

### Comparison argument checks

```sh
python -m pytest -ra -v -m cpu_safe tests/extensions/test_comparison_options.py
```

Check the near-tile CNN argument pair first. Reject an exact single tile and accept valid dimensions as far as the explicit device check. The six entry points should reject an unavailable CUDA request before importing model dependencies. Check that `auto` rejects a CPU fallback for neighborhood attention. Retired comparisons and invalid tolerances must stop before allocation. These checks use a stand-in backend and command arguments.

### Example gradient diagnostics

```sh
python -m pytest -ra -v -m cpu_safe tests/test_gradient_comparison_examples.py
```

Expect twelve metadata passes with four model cases deselected. Synthetic differences without a criterion must say `REVIEW`. Empty strict comparisons, nonfinite gradients, malformed input shapes and missed tolerances must say `FAIL`. Confirm that the SSHR constructor passes the requested precision to all five reducers. The default now forwards `None` to the reducer. Specify `torch.float64` for the previous fixed double accumulation. A parameter disconnected on one path must fail even when both paths were allowed to omit it. These checks use stand-in parameters, synthetic gradients and a metadata-only tile grid. Verify that a missing gradient is reported and the mapped SGD step changes each parameter by -0.125. No attention installation is required. Check the shifted final row, exact final column and the reduced head without a spatial window.

For the three T47 failures use the focused command below. Expect three passes. A stride-two convolution supplies the grid for twofold upsampling. Dilation changes the trailing border and the safe step. A variadic-input error means the attention guard hid the input signature. These checks use metadata only.

```sh
python -m pytest -ra -v -m cpu_safe tests/engine/test_engine_config_cache.py::test_install_and_restore_every_supported_layer_type tests/engine/test_engine_config_cache.py::test_backward_plan_uses_dilated_effective_kernel_for_overlap tests/layers/test_streamingneighborhoodattention.py::test_dilated_fixture_residue_envelope_and_shifted_final_crop
```

### T03 device selection

Use this selection for the marker checkpoint. The first command only inspects test IDs. The second uses synthetic cases and tensor diagnostics. It should reject missing CUDA or CPU input before a model call.

```sh
python -m pytest --collect-only -q
python -m pytest -ra -v -m cpu_safe tests/test_device_selection.py tests/equivalence/test_reference.py
```

Record the collected totals at the exact revision. Expect ten focused passes and four CUDA deselections in the second command. Stop if default collection selects a forward, backward or any unclassified model case. An import error indicates a setup or collection problem. Default collection still excludes the optional attention variants file. The CUDA fixture imports its backend only after opt-in. The two named constructor controls guard every module call and use meta tensors. The attention layer module now defers optional imports until a GPU case needs them. See [device classifications](tests/README.md#device-selection-t03) for scope. Use the exact GPU selections below. A broad marker can import other optional backends. Record deselections and skips separately.

## 3. CUDA engine check

Run inside a GPU allocation. Repeat this preflight in every new GPU environment, including after installing NATTEN.

```sh
nvidia-smi
python -c "import torch, sys; print(torch.__version__, torch.version.cuda); sys.exit('STOP: CUDA unavailable') if not torch.cuda.is_available() else print(torch.cuda.get_device_name(0))"
```

**Stop unless a CUDA device name is printed.** CUDA visibility alone cannot make arbitrary tests GPU-only. The selected case explicitly places its module and inputs on CUDA.

### Inspect the CUDA selection

On a CUDA host, after the preflight, inspect the exact paths before running a model. These two commands collect cases only.

```sh
python -m pytest --collect-only -q -m cuda tests/equivalence/test_reference.py tests/engine/test_engine_config_cache.py::test_backward_replay_uses_autocast_only_for_low_precision tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
python -m pytest --collect-only -q -m natten tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
```

Expect seven CUDA cases and one NATTEN case. The latter must be the same strict smoke present in the CUDA list. An empty selection or an unexpected CPU control is a selection failure. Collection does not exercise a backend. Use the precise invocations below to execute the cases.

### Frozen BatchNorm on CUDA

After the section 3 preflight, check a model with fixed running statistics and trainable convolutions.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_frozen_batch_norm.py tests/equivalence/test_frozen_batch_norm.py
```

Check each FP64 comparison for outputs, input gradients and named trainable gradients. BatchNorm affine gradients must be absent in both paths. An optimizer step must leave the fixed weights intact. Replacing or modifying a running buffer between passes must stop replay before gradients accumulate. Treat any skip as missing evidence.

### Grouped crop ownership on CUDA

After the section 3 preflight, compare shifted tile ownership and the frozen FP64 reference on the same GPU.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_grouped_crop_ownership.py
```

Expect five passes. Opposing three-cell losses on a ten-cell tile must leave a four-cell step. The final origin on a 23 by 25 image must be (13, 15). Every position must have exactly one owner in each pass. Check reducer outputs, input gradients, named parameter gradients and optimizer updates across the four image sizes. A mismatch at the shifted edge or a missing contribution needs investigation.

### Specialized layers on CUDA

Run the section 3 preflight in the GPU allocation first. Stop on failure. Select ordinary FP64 and precision controls with:

```sh
python -m pytest -ra -v -m "cuda and not natten and not cuda_integration" tests/layers
```

Every selected case should pass on compatible hardware. Record optional BF16 availability with the result. Check gradients at shifted borders, normalization axes, upsampling edges, parameter sharing and mixed precision. Report missing hardware separately. For the two extra hardware controls below use a BF16-capable GPU and a working CUDA Inductor environment with Triton and a compatible compiler. A compilation failure or graph break leaves the full-graph comparison open.

On an allocated CUDA device after section 3 preflight, run the three gradient cases together after T40T. The attention fixture uses an ordinary fixed 7 × 7 average and no optional backend. This invocation disables pytest's local result cache for read-only checkouts.

```bash
git rev-parse HEAD
python -c "import sys, torch; sys.exit('STOP: CUDA unavailable') if not torch.cuda.is_available() else print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" || exit 1
python -m pytest -ra -v -m "cuda and not natten and not cuda_integration" tests/layers/test_streaminglayernorm.py::test_streaming_engine_pointwise_after_channel_layer_norm_shifted_overlap_gradients tests/layers/test_streamingmerge.py -k 'attention_residual or streaming_engine_pointwise_after_channel_layer_norm_shifted_overlap_gradients' --tb=long -p no:cacheprovider
```

Expect three passes. Record the revision, PyTorch and CUDA versions and any failures. The pointwise comparison requests IEEE FP32 for the full and tiled convolutions. Both residual paths use contiguous NCHW storage inside the stand-in’s average pool. The surrounding attention interface stays NHWC. Both FP32 input gradients must also match the explicit window calculation. The FP64 test checks both shifted grids.

If a residual fails, check the contiguous control first. The channels-last probe also failed outside the engine on the owner’s T40S stack. A failure confined to that diagnostic layout cannot establish a tile ownership error.

- For attention, compare the direct pool gradient in channels-last storage and contiguous NCHW storage with the window sum. If both agree, isolate ownership and replay. If either fails outside the engine, keep the full-image gradient as disputed evidence and record the precise torch and CUDA versions.
- For normalization, compare the gradient entering normalization from the full and replayed pointwise projections with the direct FP64 contraction. A difference before scale reduction is an upstream problem. A discrepancy with the same upstream calls for inspecting the saved inputs, the normalization derivative and the order of addition.

Cache installation must fail when an image is pending. Nearest doubling needs an input stride divisible by two on both axes.

```sh
python -m pytest -ra -v -m "cuda and cuda_integration and not natten" tests/layers
```

### Normalization and scaling on CUDA

After the section 3 preflight, Stephan can run this selection outside the fixed groups.

```sh
python -m pytest -ra -v -m cuda tests/layers/test_normalization_contract.py
```

Expect eight passes and zero skips. Two shared-child controls cover rank-two and rank-four aliases. Five FP64 image sizes compare normalization and scaling on two branches. The final control must reject an invalid channel count with the original error attached. Whole-layer checks leave shifted multi-tile equivalence open.

### Channel normalization and scale on CUDA

Run the section 3 preflight first. Use the local attention stand-in to check gradients through the halo. This selection runs without the optional attention backend.

```sh
python -m pytest -ra -v -m cuda tests/layers/test_streaminglayernorm.py tests/layers/test_streamingneighborhoodattention.py::test_channel_norm_attention_halo_fp64_gradients tests/layers/test_normalization_contract.py::test_shared_child_direct_alias_keeps_native_semantics
```

Compare the untiled and tiled outputs, inputs and all named parameter gradients across shifted tiles. Frozen parameters must stay fixed. Hooks on the original child must fire in both passes and work after restoration. The small-gradient checks without autocast use matching FP16 or BF16 inputs and affine parameters; the autocast checks separately cover FP32 affine parameters. Missing BF16 support leaves that case open. A mismatch in dtype, bias ownership or a halo contribution needs investigation.

### Reference conversion on CUDA

Run section 3 preflight first. For the migrated reference interface use the focused cases below. The independent native copy must receive its own gradients, and replay must preserve shared low-resolution contributions across the shifted edge.

```sh
python -m pytest -ra -v -m cuda tests/layers/test_streaminglayernorm.py::test_streaming_channel_layer_norm_matches_channel_layer_norm_forward_and_backward tests/layers/test_streaminglayernorm.py::test_streaming_channel_layer_norm_without_affine_backpropagates_input tests/layers/test_streamingupsample.py::test_local_rectification_shifted_tile_gradients_keep_bilinear_dependencies tests/engine/test_output_structure_forward_backward.py::test_strided_conv_backward_accepts_gap_before_shifted_final_replay_row
```

Expect four passes without skips. Compare both inputs and every named weight gradient in the rectification case. A reference module sharing the installed gradient buffer invalidates the comparison.

### Convolution identity on CUDA

After the section 3 preflight, Stephan can run this selection outside the fixed groups.

```sh
python -m pytest -ra -v -m cuda tests/layers/test_convolution_installation.py
```

Expect 3 passes and zero skips. For each of three FP64 image sizes both branches must contribute to the same weight. Compare reference and converted gradients before the optimizer step and weights afterwards. These direct controls leave shifted multi-tile replay and autocast behavior open.

### Interpolation installation on CUDA

After the section 3 preflight, Stephan can run this selection outside the fixed groups.

```sh
python -m pytest -ra -v -m cuda tests/layers/test_upsampling_contract.py
```

Expect 7 passes and zero skips. Three shifted bilinear sizes should match the native FP64 input gradients across seams. Nearest replay must give zero in the clipped first column and four elsewhere. Standalone nearest forward works with no tile. Missing sides must raise a diagnostic on backward. These controls cover local interpolation and leave whole-model replay open.

### Preparation against direct CUDA outputs

Run the section 3 preflight in the same GPU allocation first. Stop on failure or a missing device. Use the same Python environment as the preflight.

```sh
python -m pytest -ra -v -m cuda tests/preparation/test_analytical_setup_cuda.py
```

Expect four passes and no skips. For tile widths 8 and 12, compare analytical paths and image sizes against independent FP64 CUDA results on a square and a larger odd rectangle. The masked case has two public leaves. The dense leaf uses one spatial grid. The fused leaf uses six payloads. Check for unexpected setup probes, reordered payloads or changed output dimensions. Skips leave the comparison open. Output values and gradients have separate controls. The separate `preparation` listener group selects these same four cases. Check issue #373 before running. A laptop without CUDA can skip this selection. The `full` group excludes it.

### Factory preparation on CUDA

Run section 3 preflight on one GPU with torchvision and timm installed. Use random initialization and an empty in-memory cache for the cold call. The tests forbid convolution forwards. No slide data, pretrained weights or attention backend is needed.

```sh
python -m pytest -ra -v -m cuda tests/models/test_factory_preparation.py
```

Expect seven passes without skips. Check frozen BatchNorm in ResNet, WSS and SSHR, four masked reducers in WSS and five in SSHR, and both TestNet gates. Strict reuse should bind a fresh ResNet and TestNet to their own layers. A missing leaf configuration, an unexpected network call or a changed cache on strict reuse is a preparation failure. See the [example commands](examples/tiling/README.md) for separate manual comparisons.

For the ConvNeXt `1.0.blocks.0.mlp.drop1` report, run the focused control first after the same preflight.

```sh
python -m pytest -ra -v -m cuda tests/models/test_factory_preparation.py::test_convnext_atto_cold_and_strict_factory_cache_reuse tests/models/test_factory_preparation.py::test_direct_preparation_rejects_active_dropout
```

Expect two passes. The factory should prepare twice with Dropout disabled and trainable parameters intact. Only cold preparation should run the gamma callbacks. Strict reuse must reject a different tile. A caller-supplied model with active Dropout must still raise the geometry error. This checks preparation only.

On a CUDA host with enough memory, use the [ConvNeXt gradient command](examples/tiling/README.md#preparation-paths-audited-for-e12) with `--no-pretrained --verbose`. Check that it gets past tracing and into both gradient paths. Record the first failing call if it stops. Judge the named differences separately. The direct tiling comparison builds its own evaluation backbone.

### Public contracts on CUDA

Run the section 3 preflight in the project environment on one GPU. Stop if preflight fails.

```sh
python -m pytest -ra -v -m cuda tests/modules/test_prepare_streaming.py tests/modules/test_streaming_public_api.py tests/integration/test_private_extensions.py
```

Expect 20 selected cases and no skips. Two existing cache shape cases are included. Check the constructor and the prepared model against their direct references. Look for an unexpected provider change on a warm plan, a leaked registration after an exception or an unmatched parameter gradient. See the two-device prediction instructions below for the separate distributed check.

For the convolution replay correction, isolate the sampled graph first in the same CUDA allocation.

```sh
python -m pytest -ra -v -m cuda tests/integration/test_private_extensions.py::test_external_graph_strict_constructor_replay -p no:cacheprovider
```

Expect three passes. The 10 × 10 control covers the short final step. At 14 × 18 and 26 × 30, a full step may leave a column unused before sampling. Both sizes must complete backward for tile widths 8 and 12 and match the native masked output, input gradient and named parameter gradients. A coverage assertion or a parity error is a failure.

### Public cache output on CUDA

Run the section 3 preflight and stop if CUDA is unavailable. Use these two FP64 cases in an environment with PyTorch and project dependencies.

```sh
python -m pytest -ra -v -m cuda tests/modules/test_streaming_public_api.py::test_prepared_cache_cuda_output_shape
```

Expect two passes. Both the reused plan and a regenerated stale plan should preserve the predicted output shape. The two-worker prediction control needs two visible GPUs, Lightning and a Gloo-capable PyTorch build. Run that selector only on an allocation that provides both devices.

```sh
LIGHTSTREAM_RUN_GLOO=1 python -m pytest -ra -v -m cuda tests/modules/test_streaming_module_gloo.py
```

Expect a single pass. Both workers should report output shape (1, 2, 16, 16) and rank zero should publish once. Keep this selector outside the laptop checks.

### Reducer parity on CUDA

Run the section 3 preflight in the same CUDA allocation. Stop if preflight fails. The suite uses a local attention stand-in and needs no optional attention package.

```sh
python -m pytest -ra -v -m cuda tests/reducers
```

By static count expect 187 selected and three deselected. Two BF16 cases can skip on unsupported hardware. Report the skip reasons. To isolate masked replay, append `/test_masked_replay.py` to the directory in this command (43 cases). Compare all public heads, the input gradient and every named parameter gradient. Watch for NaNs on an empty mask, a reordered six-input payload feeding one prediction or a branch losing its share of a shared weight gradient on shifted edges.

For the reducer regression, use the same CUDA preflight and rerun the three affected groups. This includes all 40 shared-domain cases so you can check shifted, disjoint and single tiles against the same reference.

```sh
python -m pytest -ra -v -m cuda tests/reducers/test_additive_reducers.py::test_custom_integer_count_end_to_end_and_checkpoint_identity tests/reducers/test_masked_replay.py::test_shared_reducer_domains tests/reducers/test_reducer_spatial_inputs.py -p no:cacheprovider
```

Expect 46 passes. Check the custom reducer's parameter and cache identity, every recorded tile origin and the rank of the auxiliary attention input. The attention cases must reach the native output and gradient comparisons.

### Input gradient capture on CUDA

Run the section 3 preflight in the same GPU allocation first. Stop if CUDA is unavailable.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_saliency_lifecycle.py tests/engine/test_saliency.py
```

Expect 20 passes, zero skips. Compare the FP64 input map, outputs and named parameter gradients with untiled PyTorch. The shifted 11 × 13 case must finish at (3, 5). Watch for an offset on a strided first layer, clipped contributions from branches, double writes, or a stale map after a failed pass. Diagnostics must distinguish a recorded zero from a missed pixel.

### Analytical-only preparation on CUDA

Run the section 3 preflight and stop on failure. Use a single CUDA device with FP64 support. Run both groups from the checkout root.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_engine_composition.py::test_raw_pixels_use_cuda_fp64_channel_constants_outside_device_context
python -m pytest -ra -v -m cuda tests/equivalence/test_reference.py
```

Expect eight normalization passes, including two shared-child alias cases, and four native reference passes. Use ordinary CPU default allocation while the images and networks reside on CUDA. Compare FP64 predictions, parameter gradients and original image bytes. Default RGB statistics and explicit one- and four-channel constants must agree over two tile sizes. Check seams and stale device buffers after binding a saved plan. The optional [real attention controls](#attention-layer-parity) remain separate. Only a fixture-local geometry rule opts in to five dilation-two parity cases. The public provider must still reject non-unit dilation.

### Engine composition on CUDA

Run the section 3 preflight in the same CUDA allocation. Stop if it fails.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_engine_composition.py
python -m pytest -ra -v -m cuda tests/engine/test_replay_lifecycle.py
```

Expect ten composition passes including the six normalization cases, and fourteen replay passes with no skips. Compare FP64 outputs, input and named parameter gradients across shifted edges on the constructor and analytical paths. After disable and cache reload the weights should still receive gradients. A stale hook can double a contribution. A mismatched output tree or a missing gradient needs investigation before interpreting tolerances. Repeat [the reference gradient selection](#reference-gradients-on-cuda) for the residual and root convolution controls.

### Engine and model parity on CUDA

Use the section 3 preflight first. Stop if unavailable. Include the project's compatible torchvision for ResNet. Use this precise list. Select these model files explicitly to isolate parity from the independent cache controls.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_analytical_multi_output.py tests/engine/test_engine_reducer_integration.py tests/engine/test_output_structure_forward_backward.py tests/engine/test_reducer_masks.py tests/engine/test_saliency.py tests/engine/test_tile_geometry.py tests/equivalence/test_architecture_parity.py tests/models/test_tile_geometry.py
```

By static count expect 74 selected and zero skipped on a fully configured device. Check the CNN, residual, ConvNeXt, segmentation and pooled heads against native PyTorch. Expect all FP64 updates and input and parameter gradients to agree at their recorded tolerances. Watch for a shifted last tile, a missing masked branch gradient or a parameter that no longer receives the optimizer update after preparation. In the fused case six internal payloads must produce a single public prediction. [Reference gradients](#reference-gradients-on-cuda) remain a separate check.

For a strict resampled-gate cache mismatch, use the same CUDA preflight and isolate the three-output case. Disable pytest's result cache if the checkout is read-only.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_analytical_multi_output.py::test_analytical_resampled_gate_outputs_and_gradients -p no:cacheprovider --tb=short
```

Expect one pass. The geometry inspection precedes strict preparation on another copy. Check that the plan is reused and all three outputs, input and named gradients and the optimizer step match the untiled FP64 reference. A fingerprint rejection stops the check before numerical comparison.

Keep strict reuse enabled on a rejection. Record the revision and the full mismatch line, including the field and zero-based entry if present. For example, `nodes[5]` identifies the sixth FX node. Pytest's on-disk result cache is independent of the supplied analytical plan.

### Backward replay on CUDA

Run the section 3 preflight in the same GPU allocation first. Stop if CUDA is unavailable.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_replay_lifecycle.py
```

Expect 14 passes and zero skips. Compare FP64 outputs, input gradients and parameter gradients with untiled PyTorch for residual paths, mixed strides and bilinear resizing. On the 9 × 13 case with 6 × 8 tiles, only rows 6–7 and columns 10–11 should receive the final query gradient (zero-based). The mean gradient should be 1/24 throughout the top-left 8 × 12 region and zero elsewhere. Check for a missing edge, a second use of reducer statistics or a cleanup error hiding the original exception. Discard partial gradients after an interrupted pass.

### Forward lifetime on CUDA

Run the section 3 preflight first in the same GPU allocation. Stop if CUDA is unavailable.

```sh
python -m pytest -ra -v -m cuda tests/engine/test_forward_lifecycle.py
```

Expect six passes and zero skips. On a 9 × 13 image with 8 × 8 tiles, look for a lost mask, duplicate callbacks at the shifted edges, changed FP64 dense or mean outputs, or a convolution weight gradient that differs from the direct CUDA reference. An injected hook failure should leave the next inference free to start. The CPU result option only moves completed outputs to host memory. Replay should reject changed inputs while accepting equal detached copies. A model edit must protect the pending pass. Two Lightning validation batches should run consecutively with inference mode disabled. This case uses the project’s Lightning dependency.

### Transaction controls on CUDA

Stephan can run these direct checks after the section 3 preflight on an available CUDA device.

```sh
python -m pytest -ra -v -m cuda tests/preparation/test_transaction_contract.py tests/preparation/test_transaction_registry.py
```

Expect four passes with no skips. Three FP64 optimizer cases use 13 by 15, 17 by 19 and 25 by 27. The update should subtract 0.1 times the image area from 0.5. The reducer case should retain its three arguments in order and expose distinct views for repeated inputs. A detached optimizer or a collapsed payload points to an installation regression. Multi-tile replay remains separate.

### Replay precision

```sh
python -m pytest -ra -v -m cuda tests/engine/test_engine_config_cache.py::test_backward_replay_uses_autocast_only_for_low_precision
```

Expect a float32 case and a bfloat16 case. Unsupported bfloat16 can skip. Record the skip separately.

### How to read an example result

The six tiling scripts use a separate reference. Use `--strict` to propagate an out-of-tolerance result. The NAT gradient path also tests each configured tolerance and its SGD update. For the other gradient scripts, `REVIEW` means the script measured a difference without a numerical threshold. A zero exit still requires inspection. `PASS` applies only to the named criteria and exclusions. `FAIL` requires the affected name, error, threshold if applicable and command. Keep the existing tolerances. A missing connected gradient or a failed masked SSHR support check should stop the command. An intentionally disconnected branch must agree on both paths. Keep numerical acceptance with Stephan.

### Full manual example inventory

Stephan runs and judges the [example command matrix](examples/tiling/README.md#owner-command-matrix). Record the integrated SHA, input shape, tile, seed, dtype, device and library versions for each entry. Start with the small CNN case below and compare the final irregular tile with the aligned controls in the matrix. Repeat the CUDA preflight before model work. Check all dense heads and masked reductions, then input and named trainable parameter gradients. Record missing gradients and the first mismatching coordinate with its tile origin. Keep the original thresholds and seed for any focused repeat.

Neighborhood attention requires an explicit CUDA device and a compatible backend. The Linux memory script requires readable process memory counters and permission to reset the process high-water mark. Camelyon training requires local pyramid TIFFs with page 4, a CSV containing `image` and `type`, a populated `test_` split, libvips and its Python bindings. Check the pretrained weight cache first. Record training startup separately from parity. Each example is manual and outside the pytest evidence.

### Comparison examples and shifted saliency on CUDA

After section 3 preflight, run the CNN command from the repository root in the installed CUDA environment. This checks the same 128-pixel tiles and 368-pixel axes that exposed the stale crop call.

```bash
python -m examples.tiling.compare_analytical_cnn --device cuda --tile-size 128 --image-height 368 --image-width 368 --strict --verbose
```

Expect two final summaries, one for the single convolution and one for the small CNN. Both must reach backward and pass strict output, input and named parameter gradient comparisons. For the single convolution expect a step of 126 and starts 0, 126 and 240 on each axis. A printed forward time alone leaves parity open. Use the [comparison guide](examples/tiling/README.md) for the ResNet and other architectures. In verbose mode check the limiting output and call per axis, the preceding blocked extent, the crop in output positions and the safe step in input pixels. If an apparently valid step produces a seam, retain the first mismatching coordinate and the tile report.

Run the section 3 preflight first. Expect four passes for the comparison runner, including streamed outputs, masked input gradients and named weight gradients. Check the first masked rows for an unexpected contribution. No optional attention backend is needed.

```sh
python -m pytest -ra -v -m "cuda and not cuda_integration and not natten" tests/test_gradient_comparison_examples.py
```

After section 3 preflight use a high-memory CUDA allocation for the 3520 × 3520 FP64 TestNet diagnostic. The default registry includes the Tanh gate. Expect one pass. Check raw support and gradients first. Each 960 × 960 tile reports four unused positions at bottom and right, with zero at top and left. The diagnostic applies the crop only away from true image edges. Cropping must preserve every nonzero contribution and equal the raw map. The historical control must expose the gap in columns 930 through 953 and the ownership control must discard nonzero tile contributions and differ from the untiled FP64 gradient beyond tolerance at a discarded contribution. Another tile can keep the final value nonzero. On failure, send the first differing tile or the ownership count and gradient details. A memory error leaves this check open.

```sh
python -m pytest -ra -v -m "cuda and cuda_integration and not natten" tests/models/test_saliency.py -p no:cacheprovider --tb=short
```

### Reference gradients on CUDA

After the preflight, compare a shifted residual and a root convolution against full-image PyTorch. The two other cases cover copying tied parameters and rejecting mixed-device buffers before a forward.

```sh
python -m pytest -ra -v -m cuda tests/equivalence/test_reference.py
```

Expect four passes on CUDA. A missing named gradient, a shifted-edge mismatch or an undetected perturbation indicates a regression. If any case skips, record the missing coverage and stop. These cases do not establish parity for all layers. The wider legacy model suite still lacks a verified GPU-only selector.

## 4. Real NATTEN on CUDA

Use a separate Linux GPU environment with Git and a compatible CUDA build toolchain. The `nat` extra pins PyTorch and a NATTEN source revision. Installation may compile CUDA extensions and change the installed torch version. Reuse an existing compatible environment if available.

```bash
python3.12 -m venv ../lightstream-nat-venv
source ../lightstream-nat-venv/bin/activate
python -m pip install -e '.[nat,test]' timm
python -m pip check
```

Repeat the **CUDA preflight in section 3**. Stop on failure. Then check the installed backend and run the unchanged strict [GPU smoke case](tests/layers/test_natten_gpu_smoke.py) with the explicitly selected non-GEMM route. The route is restored after the test.

```bash
python -c "import natten; print(natten.__version__)"
LIGHTSTREAM_REQUIRE_NATTEN=1 LIGHTSTREAM_NATTEN_GEMM_ROUTE=off python -m pytest -ra -v -s -m natten tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
```

For an already configured PowerShell GPU environment, restore both environment variables after the run.

```powershell
$previous = $env:LIGHTSTREAM_REQUIRE_NATTEN
$previousRoute = $env:LIGHTSTREAM_NATTEN_GEMM_ROUTE
try {
    $env:LIGHTSTREAM_REQUIRE_NATTEN = '1'
    $env:LIGHTSTREAM_NATTEN_GEMM_ROUTE = 'off'
    python -m pytest -ra -v -s -m natten tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
} finally {
    $env:LIGHTSTREAM_REQUIRE_NATTEN = $previous
    $env:LIGHTSTREAM_NATTEN_GEMM_ROUTE = $previousRoute
}
```

The previous default-route smoke remains available with the same strict assertions:

```bash
LIGHTSTREAM_REQUIRE_NATTEN=1 python -m pytest -ra -v -m natten tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
```

Record the selected route. One reported setup passed the five investigated parity cases with GEMM off and failed them with GEMM on; this does not establish a verdict for this smoke or a different device. A GEMM-on smoke failure remains a failure, not a pass from the separate accuracy evidence.

Expect one pass. The case checks CUDA at the attention boundary, compares full and streamed outputs, input and parameter gradients, and updated weights. A missing backend, incompatible version, skip or missing test ID leaves this check unverified. Stop on failure. Run the separate parity group only after this smoke passes.

### Attention layer parity

Use the section 4 allocation and environment only. After the strict smoke
passes, run the primary strict comparison with NATTEN GEMM off and both
PyTorch and NATTEN TF32 disabled. It compares native and streamed NCHW values,
positional bias and gradients, including shifted boundaries. The test-scoped
settings are restored afterward.

```bash
LIGHTSTREAM_REQUIRE_NATTEN=1 \
LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1 \
LIGHTSTREAM_NATTEN_DISABLE_TF32=1 \
LIGHTSTREAM_NATTEN_GEMM_ROUTE=off \
  python -m pytest -ra -v -s -m natten \
  tests/layers/test_streamingneighborhoodattention.py --tb=short -p no:cacheprovider
```

Expect 21 selected and require all 21 to pass for this check. Five focused
cases passed with GEMM off in a prior owner run; the full 21-case selection
under these settings remains unverified. Record the revision, device, route
and any skips. A missing backend is a setup gap; a numerical mismatch remains
a failure and needs investigation.

### GEMM-on strict parity check

To investigate the same 21 cases with GEMM on, run the following separately.
It retains the original strict assertions and tolerances and restores the
route and precision settings afterward.

```bash
LIGHTSTREAM_REQUIRE_NATTEN=1 \
LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1 \
LIGHTSTREAM_NATTEN_DISABLE_TF32=1 \
LIGHTSTREAM_NATTEN_GEMM_ROUTE=on \
  python -m pytest -ra -v -s -m natten \
  tests/layers/test_streamingneighborhoodattention.py --tb=short -p no:cacheprovider
```

A prior owner run on one GPU reported five failures under these GEMM-on
settings. Keep those failures visible and record the full result; this strict
check is separate from the [GEMM-on accuracy budget evidence](#establish-a-separate-gemm-on-accuracy-budget).

### Investigate the five attention parity failures

Stephan reported five failures with both TF32 controls disabled. Keep the failing assertions and record the exact revision and device. After the section 4 smoke passes, use the same CUDA host and pinned backend. First check the dilated bias indices with known logits.

```bash
LIGHTSTREAM_REQUIRE_NATTEN=1 python -m pytest -ra -v -m natten tests/layers/test_natten_fp64_routes.py::test_dilated_reference_relative_bias_indices
```

Expect one exact match. Stop if that control fails or skips. For the failing case, compare the same inputs and tolerances on both routes. Set the route to `on` for one run and `off` for the other. The following selection covers one dilated layer and four two-layer cases.

```bash
LIGHTSTREAM_REQUIRE_NATTEN=1 LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1 LIGHTSTREAM_NATTEN_DISABLE_TF32=1 LIGHTSTREAM_NATTEN_GEMM_ROUTE=on python -m pytest -ra -v -s -m natten tests/layers/test_natten_fp64_routes.py -k against_fp64
```

Save the route, first differing tensor and location, and the full-frame and tiled FP64 differences. Check outputs, input gradients and each named gradient. Record an unavailable route separately. A close match between the FP64 references leaves the original parity failures open. See the [precision and tile diagnostics](tests/README.md) for the earlier stage comparisons and per-tile replay controls.

### Establish a separate GEMM-on accuracy budget

First check the budget schema and its rejection of an exceeded limit. These two cases use fixed data and do not execute a model.

```bash
python -m pytest -ra -v -m cpu_safe tests/layers/test_natten_gemm_accuracy.py::test_gemm_accuracy_budget_requires_complete_finite_limits tests/layers/test_natten_gemm_accuracy.py::test_gemm_accuracy_budget_detects_exceedance -p no:cacheprovider
```

Expect two passes. After the strict smoke and the [dilated bias control](#investigate-the-five-attention-parity-failures), collect evidence in the same pinned CUDA environment. No GEMM-on budget is assumed. The 14 selected cases cover seven configurations with two seeds, including two tile sizes for the same single-layer image, dilation 2, and two-layer attention. Full-frame and streamed FP32 outputs, input gradients and named parameter gradients are compared with the same explicit FP64 reference and with each other.

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv
env -u LIGHTSTREAM_NATTEN_ACCURACY_BUDGET \
LIGHTSTREAM_EVIDENCE_REVISION="$(git rev-parse HEAD)" \
LIGHTSTREAM_REQUIRE_NATTEN=1 \
LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE=1 \
LIGHTSTREAM_NATTEN_DISABLE_TF32=1 \
LIGHTSTREAM_NATTEN_GEMM_ROUTE=on \
  python -m pytest -ra -v -s -m "cuda and natten" \
  tests/layers/test_natten_gemm_accuracy.py::test_gemm_on_accuracy_evidence \
  --tb=short -p no:cacheprovider
```

With no `LIGHTSTREAM_NATTEN_ACCURACY_BUDGET` file, the cases emit
`NATTEN_ACCURACY_REVIEW` records and end as **14 skipped: REVIEW** after
measurement. This is not a numerical pass, even if pytest exits zero. Any
missing device, nonfinite value, FP64 tiled-reference failure or other error
is not a review result. Preserve the complete output and record driver,
device, versions and revision; repeat on the representative devices and
software configurations for which a budget would apply. Error records include
maximum and p99 absolute error, relative error away from the stated cutoff,
the existing strict-bound mismatch count, and the maximum-error coordinate.

Stephan determines the separate acceptance limits from that evidence and the
workload's accuracy needs. The optional JSON budget has exactly three
comparison keys: `full_vs_fp64`, `stream_vs_fp64`, and `stream_vs_full`.
Each contains `output`, `input`, and `parameter` objects, each with
finite, nonnegative numeric `atol` and `rtol`. No default numbers are
provided. A file can use the following shape after replacing every `null`
with a reviewed number; the placeholders are intentionally rejected:

```json
{
  "full_vs_fp64": {
    "output": {"atol": null, "rtol": null},
    "input": {"atol": null, "rtol": null},
    "parameter": {"atol": null, "rtol": null}
  },
  "stream_vs_fp64": {
    "output": {"atol": null, "rtol": null},
    "input": {"atol": null, "rtol": null},
    "parameter": {"atol": null, "rtol": null}
  },
  "stream_vs_full": {
    "output": {"atol": null, "rtol": null},
    "input": {"atol": null, "rtol": null},
    "parameter": {"atol": null, "rtol": null}
  }
}
```

Set `LIGHTSTREAM_NATTEN_ACCURACY_BUDGET` to the approved JSON file and
repeat the command **without** `env -u LIGHTSTREAM_NATTEN_ACCURACY_BUDGET` to
enforce those explicit limits. A pass applies only
to those supplied limits and selected cases; it does not change or replace
the existing strict tests or resolve their GEMM-on failures.

### Attention model variants

Deferred to Stephan on the dedicated CUDA host in section 4. After the CUDA preflight and strict smoke, use the same compatible NATTEN and timm environment.

```bash
LIGHTSTREAM_REQUIRE_NATTEN=1 python -m pytest -ra -v -m "cuda and cuda_integration and natten" tests/models/test_streaming_nat_variants.py
```

Expect six passes across nano and pico. Compare the native and channel-first configurations, check rejection of unavailable weights and require identical predictions after direct state restoration. Any skip leaves the corresponding variant unverified.

## 5. Packaging and docs

### Check API discovery on a laptop

In the existing test environment run `python -m pytest -ra -m cpu_safe tests/test_documentation_references.py`. Expect one pass. The case reads the YAML with PyYAML from the test extra. It checks the Python handler's root search path, nested inspection flag, package markers and declared names. The site still needs its separate strict build.

#### Reuse the isolated PowerShell environment

If the isolated install and `pip check` already succeeded, skip the setup block below. Run this from the checkout root. The strict command reads the working tree directly. It should finish without warnings and generate `api/geometry/index.html`. If it fails, stop at the first error. Record a configuration error separately from an API lookup failure.

```powershell
$docsPython = (Resolve-Path '..\lightstream-site-venv\Scripts\python.exe' -ErrorAction Stop).Path
& $docsPython -m mkdocs build --strict --site-dir ../lightstream-check-site
if ($LASTEXITCODE -ne 0) { throw 'Read the first strict site failure' }
& $docsPython -m mkdocs serve --dev-addr 127.0.0.1:8000
```

Look for both operand classes as described below. Keep `allow_inspection: false` under `plugins → mkdocstrings → handlers → python → options`. A `PythonConfig` error naming this flag means the handler received an option at the wrong level. The Material lifecycle notice is informational.

#### Create a docs environment once

For the site alone, use a fresh sibling environment in PowerShell. These commands install the documentation tools listed under `docs` in `pyproject.toml`. They avoid changing Poetry's copy of `build`. Stop on an error and keep the first warning. The source reader searches the repository root with inspection disabled.

```powershell
$docsDir = Join-Path (Split-Path (Get-Location).Path) 'lightstream-site-venv'
if (Test-Path -LiteralPath $docsDir) { throw 'Choose a new directory or use the existing docs interpreter' }
python -m venv $docsDir
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$docsPython = Join-Path $docsDir 'Scripts\python.exe'
& $docsPython -m pip install mkdocs "mkdocstrings[python]" mkdocs-material mkdocs-caption
if ($LASTEXITCODE -ne 0) { throw 'Check the docs requirements' }
& $docsPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Resolve the docs environment conflict' }
& $docsPython -m mkdocs build --strict --site-dir ../lightstream-check-site
if ($LASTEXITCODE -ne 0) { throw 'Read the first strict site failure' }
& $docsPython -m mkdocs serve --dev-addr 127.0.0.1:8000
```

Open [the geometry reference](http://127.0.0.1:8000/api/geometry/). Under **Describe a call**, look for `Operand` and `SpatialOperand`. Expect the strict build to exit successfully without warnings and show both definitions. A name in source alone cannot prove the static reader can reach it. Use Ctrl+C to stop the preview.

### Build the distributions and site together

Return to the dedicated project environment in section 1 for the wheel, source archive and installed examples. Keep Poetry’s own tool environment separate.

```sh
python -m pip install -e ".[docs]" build
python -m pip check
python -m build --outdir ../lightstream-check-artifacts
python -m mkdocs build --strict --site-dir ../lightstream-check-site
```

Look for a new wheel and source archive in `../lightstream-check-artifacts` and a successful strict build with `../lightstream-check-site/index.html`. Check command exit codes to avoid mistaking older artifacts for a successful build. Neither command publishes anything. For an optional browser preview run `python -m mkdocs serve` and stop it with Ctrl+C.

To check the installed package, use an empty temporary environment with the supported PyTorch dependencies. Install the newly built wheel using its exact path. From a directory outside the source checkout, use the same interpreter for this import control.

```sh
python -I -c "from importlib.util import find_spec; from lightstream import analyze_geometry, prepare_streaming; from lightstream.core.engine import StreamingEngine; from lightstream.core.engine.streaming_engine import StreamingEngine as InstalledEngine; assert StreamingEngine is InstalledEngine; assert find_spec('lightstream.core.scnn') is None; assert find_spec('lightstream.core.layers.streamingconv') is None; print(StreamingEngine.__module__)"
```

Expect the engine implementation path. An import failure points to a missing dependency or omitted package. A positive lookup for a retired module means a shim or an older distribution is still present. Record the wheel filename and interpreter path with the result.

Open the tiling guide and follow the CNN walkthrough link. Expect a clean build and readable diagrams. Check the successive widths 30, 28 and 26, the shifted final crop and the sum of input contributions across a seam. On a CUDA allocation only, after the section 3 preflight, run the first Python block in `docs/concepts/cnn_walkthrough.md` followed by the cache block in the same interpreter. Expect FP64 parity on the full image and both gradient paths. A missing CUDA device leaves this comparison open.

### Strict site and data examples

After installing the section 5 dependencies, run the strict command above. Open the home page and follow **Testing and troubleshooting** to the device guide, historical inventory and current coverage map. Check that the generated forward geometry reference shows `build_forward_plan` and `bind_forward_plan`. Verify that equations render and the shifted crop diagram matches the walkthrough. Record missing links or scripts separately from build errors. Record the example results with the build SHA.

On the laptop, save the single Python block from each linked source page in the directory next to the repository. Use the filenames below. Use a fresh process for each command.

| Page | Owner command from the root | Expected result |
| --- | --- | --- |
| [Geometry API](docs/api/geometry.md) | `python ../check_geometry.py` | The private sine rule resolves and a fresh registry has no sine rule. |
| [Layer API](docs/api/layers.md) | `python ../check_layers.py` | The last tile begins at (48, 48). Its callback snapshot survives a change to the original location. |
| [Data loading](docs/tutorials/dataloading.md) | `python ../check_loader.py` | The normalized tensor is finite. The byte counts are `16683 66732`. |

The three blocks use registry metadata, coordinates and input data. Keep prediction, training, saliency, model factories and extension examples on CUDA after the section 3 preflight. Pass `--device cuda` explicitly to any gradient comparison that accepts a device. Stop on the first failure and report the page, revision and traceback.

### Private registry and warm preparation

In the installed development environment run the strict build from section 5. On CUDA only, pass the section 3 preflight first. Save the Python block from `docs/modules/preparation.md` as `cache_example.py` and the training block from `docs/tutorials/custom_models.md` as `block_example.py`. Combine the Python blocks from `docs/developer_guide/extensions.md` in order into `signal_example.py`. Put these files together outside the repository. From that directory run:

```sh
python cache_example.py
python block_example.py
python signal_example.py
```

Expect strict cache reuse and a (1, 4, 67, 83) output, a completed optimizer step and FP64 parity on the masked custom head. Watch for a changed parameter name, lost gradient or a cache hit with the wrong provider.

### Follow the engine lifecycle

After the strict site build in section 5, use the [execution diagram](docs/architecture/index.md) to find preparation, the delayed backward pass and reducer release. Follow the [API index](docs/api/index.md) to the supported names, including the direct engine export and the migration notes. Look for an empty page, a stale cache argument, an incorrect unit or an unresolved cross-reference. The [import controls](#engine-composition-and-supported-imports) exercise lazy resolution and shared engine identity.
### Owner tutorial checks

Use the strict site command above. Verify links and captions on the [quickstart](docs/getting_started/quickstart.md), [training guide](docs/tutorials/classification.md) and [segmentation example](docs/tutorials/segmentation.md). Use a separate interpreter for each Python block. In a CUDA allocation pass the section 3 preflight first. Stop if unavailable. Expect one tiled prediction of shape `(1, 1, 67, 83)`, and one replay. Verify one optimizer step in the training tutorial. The Lightning example should reach `global_step == 1`. The masked segmenter returns a dense map and a scalar head.

For model-specific instructions see [ResNet](docs/models/resnet.md), [ConvNeXt](docs/models/convnext.md) and [attention](docs/models/nat.md). Keep the latter on compatible owner-managed hardware under section 4. A shape mismatch, stale model alias or missing head gradient indicates a guide or factory problem. Record strict rendering and examples separately.

## 6. Send results to Sol

Use `-ra` for skip and failure reasons. Add `--junitxml=../lightstream-results.xml` to an individual pytest invocation to save a report. Use a distinct filename per run. A zero exit code can include skips. Zero tests collected is not a pass.

```text
Owner verification for <task or PR>, refactor SHA <git rev-parse HEAD>
Machine / OS / Python / torch / CUDA / GPU / NATTEN:
Exact command:
Passed / failed / skipped / unrun:
First failure and traceback or report path:
Last passing SHA for this case, if known:
Please record this against the tested revision and triage any defect.
Continue unrelated implementation without waiting for further runs.
```

Keep full logs locally. Send Sol the relevant failure and revision first. For the broader project see [tracker #373](https://github.com/DIAGNijmegen/lightstream/issues/373).
