# Running the NAT-Mini attention checks

## CPU spatial-ordering cost analysis

The spatial token-ordering proposal has a stdlib-only, CPU-reproducible cost
analysis. Run it from the repository root:

```powershell
python attention/spatial_order_analysis.py
python -m unittest attention.test_spatial_order_analysis -v
```

It writes JSON, CSV and Markdown under
`attention/results/spatial_order_analysis/`. The model enumerates every query's
exact shifted 7×7 neighborhood, maps original query/key coordinates through
the proposed permutation, and deduplicates scheduled BlockMask64 query/key
block pairs. Its primary cost is scheduled pairs × 4096 because a final ragged
block still executes as a full 64×64 tile. It also reports a secondary
valid-clipped estimate and the 49 useful neighborhood positions per query.
The saved table also reports useful-neighbor utilization (useful positions
divided by scheduled full-tile positions).
This is a work proxy, not a latency or speedup estimate; it excludes permutation
and copy costs, compiler behavior and kernel optimizations.

For NAT-Mini stages 56, 28, 14 and 7 (depths 3, 4, 6 and 5), row ordering
has the lowest primary cost or ties the best candidate at every stage. At
56×56 it schedules 343 blocks (1,404,928 tile positions), versus 361 for 8×8,
459 for 4×16 and 351 for 16×4. At 28×28 it schedules 61 blocks (249,856),
versus 87 (356,352), 68 (278,528) and 65 (266,240). At 14×14 row and 4×16 tie
at 11 blocks (45,056); at 7×7 all four layouts schedule one block (4,096).
The tie rule selects row. Therefore the spatial GPU implementation stops here;
the existing attention wrapper and profiler remain unchanged. The evaluated
layouts are row, 8×8, 4×16 and 16×4 rectangular tiles at block size 64. This result does not rule
out different Q/K tilings, padding, Morton ordering or other block sizes.

The tests also compare the shifted-neighborhood enumeration against an
independent dense oracle on a small ragged shape, and verify permutation
round-trip, all 49 neighbor coordinates and RPB indices at all four stages.

Run these commands from the repository root in PowerShell. They use the existing
GPU image and a disposable container. The repository is mounted read-only at
`/workspace`; `attention/` is overlaid read-write for reports and caches.

```powershell
$repo = (Get-Location).Path
docker run --rm --gpus all `
  --mount "type=bind,source=$repo,target=/workspace,readonly" `
  --mount "type=bind,source=$repo/attention,target=/workspace/attention" `
  -w /workspace `
  -e TORCH_HOME=/workspace/attention/.cache/torch `
  -e TORCHINDUCTOR_CACHE_DIR=/workspace/attention/.cache/inductor `
  -e TRITON_CACHE_DIR=/workspace/attention/.cache/triton `
  -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 `
  --entrypoint bash `
  stephand1993/weiss:26.07-py3-natten0175 `
  -lc 'python attention/full_nat_mini_flex.py --list-options'
```

The full comparison defaults to FP64 primary correctness and FP32 compiled TRITON diagnostics. The backend defaults to TRITON and compile mode to `default` for lower precision reports only. Replace the final `-lc` command with any of these
examples, keeping it as one quoted PowerShell argument:

```text
python attention/full_nat_mini_flex.py --output attention/results/current.json
python attention/full_nat_mini_flex.py --report-dtypes --output attention/results/fp64_only.json
python attention/full_nat_mini_flex.py --report-dtypes float32 float16 --output attention/results/fp64_and_diagnostics.json
python attention/full_nat_mini_flex.py --check-attention-layer --output attention/results/layer_fp64.json
python attention/full_nat_mini_flex.py --weights pretrained --output attention/results/pretrained.json
python attention/full_nat_mini_flex.py --weights checkpoint --checkpoint attention/model.pth --output attention/results/checkpoint.json
python attention/full_nat_mini_flex.py --baseline-only --output attention/results/natten_baseline.json
```

Every accuracy, layer and RPB run saves detailed JSON plus a compact CSV and
Markdown summary. If `--output` is omitted, the driver creates a unique
UTC-timestamped report under `attention/results/`. With an explicit JSON path,
the summary files share its stem. Console output stays human-readable and
compact; it never includes the full report dictionary. `--list-options` prints
an options table. Use `--verbose` to show a compact parameter-gradient error
distribution and the five largest parameter differences. A primary FP64
failure also prints the largest five differences automatically. Lower-precision
rows say `INFO (non-gating)` when completed; that is not an FP64 pass claim.
Unexpected top-level errors print one concise reason and save a detail log in
`attention/results/`.

`--report-dtypes` takes zero or more choices (`float32`, `float16`). With no
values it disables all lower precision reports; without the option, FP32 is
reported by default. FP64 is always eager native FlexAttention, compared with
the configured unfused NATTEN FP64 route (default GEMM; naive is explicitly selectable). This primary comparison converts identical
canonical FP32 weights and inputs to double and retains actual double precision
through checks. Its bounds are `rtol=1e-8, atol=1e-10` for output, input and all
parameter gradients, and `rtol=1e-8, atol=1e-12` for the SGD delta.

The optional FP32 diagnostic uses compiled TRITON. FP16 uses CUDA autocast with FP32 master weights and no loss scaling. FP64 settings are fixed to eager Flex, mask block size 128 and pre-Q scaling; `--mask-block-size` and `--qk-scaling` affect lower precision reports only. Both are non-gating and reported apart
from the FP64 result. Existing `--backend`, `--compile-mode`, kernel tuning and
reference-selection arguments affect lower-precision reports only. Lower
precision unsupported/non-finite cases have their own status; only primary
FP64 failure affects overall success. Do not silently cast values when
comparing FP64 results.

The harness workload is full NAT-Mini, batch one, 224x224, evaluation mode with
autograd enabled. `--weights pretrained` downloads the supported pretrained
checkpoint; `--weights checkpoint --checkpoint PATH` loads a local checkpoint.
Record checkpoint identity with the report. The existing
`--natten-reference gemm` default is preserved; `naive` remains an explicit
option. The installed FP64 GEMM route has passed full forward, backward and rounded SGD update checks.


`--check-attention-layer` uses the same FP64 primary checks on a bounded layer
diagnostic. It is not a substitute for the full-model result.

The strict environment disables PyTorch's inherited cuBLAS TF32 override before
import. Preserve it when comparing the historical FP32 reports. Historical
reports retain their original meaning: the random FP32/TRITON comparison to
naive passed its then-current checks, the pretrained FP32 comparison's overall
status was failure due to one SGD delta, and the GEMM route comparison failed.
None of these establish the new FP64 gate.

The commands above are correctness checks, not performance benchmarks. Cold
compile time and a single execution do not establish warmed performance. The
separate full-model profiling driver and its current results are documented
below; streaming and production integration remain deferred.


## Verified full-model reports

The current driver passed the primary FP64 checks for random and pretrained weights. Reports include all 253 parameter gradients (including 18 RPB tensors), the input gradient, 259 forward/stage/gradient comparisons and actual rounded SGD deltas. Random-weight FP32/TRITON and FP16/AMP diagnostics completed; pretrained FP32/TRITON completed. See [random report](results/full_nat_mini_fp64_random.json) and [pretrained report](results/full_nat_mini_fp64_pretrained.json). The optional FLASH report has primary FP64 status pass and lower precision diagnostic error because CuTe/FlashAttention is unavailable in the image. Baseline-only runs skip all lower precision reports and do not establish full parity. Docker containers were removed after the verified runs.

## Warmed full-model profile

The profiler runs a pretrained, batch-one 224×224 evaluation/autograd workload
in a fresh worker for every precision/implementation pair. It records five
warmups, 30 timed repetitions, and three allocator-memory samples. Device-time
columns use CUDA events; backward device time includes loss construction. Total
time is synchronized wall time, and peak allocated memory is PyTorch allocator
memory. First-call time includes mask setup and compile/cache-load costs; use
the warmed columns for comparisons.

To run the default eight-case matrix with a new shared fixture and oracle:

```powershell
python attention/profile_nat_mini.py --verbose --trace float32_flex_triton
```

To reproduce the fixture used in the latest profile, reuse its preserved assets:

```powershell
python attention/profile_nat_mini.py --reuse-assets attention/results/profile_20261206_150008 --verbose --trace float32_flex_triton
```

The latest [JSON report](results/profile_20261206_150515/profile.json) and
[summary](results/profile_20261206_150515/profile.md) contain all eight
successful runs. Both FP64 cases passed the oracle checks with all 253
parameter gradients, input gradient, 18 RPB tensors and actual rounded SGD
deltas. The six lower-precision rows are finite, complete diagnostics and do
not claim FP64 tolerance. Their warmed totals and peak allocated memory were:

| Precision | Implementation | Forward device (ms) | Backward + loss device (ms) | Total wall (ms) | Peak allocated (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| FP64 | NATTEN GEMM | 26.722 | 72.785 | 104.520 | 456.48 |
| FP64 | Flex eager | 419.693 | 872.424 | 1360.296 | 2207.46 |
| FP32 | NATTEN GEMM | 8.602 | 13.293 | 23.023 | 237.12 |
| FP32 | Flex eager | 415.991 | 840.773 | 1314.672 | 1643.40 |
| FP32 | Flex compiled TRITON | 10.504 | 17.185 | 29.640 | 235.78 |
| FP16 AMP | NATTEN GEMM | 12.250 | 19.320 | 33.350 | 220.02 |
| FP16 AMP | Flex eager | 472.985 | 811.358 | 1372.608 | 1667.29 |
| FP16 AMP | Flex compiled TRITON | 12.672 | 19.268 | 33.983 | 212.05 |

In this workload, compiled FP32 was slower than NATTEN by warmed wall time;
FP16 AMP was about tied but slightly slower. Allocated memory was 0.6% lower
for compiled FP32 and 3.6% lower for FP16 AMP. No warmed speedup was observed.
The measured trace for compiled FP32 recorded 75 kernel events and six distinct
attention kernel names. RTX 3090 is the only validated GPU so far; RTX 40-series
and RTX 50-series still need coverage.

## Minimal FP32 profiler configurations

The profiler accepts `--compile-mode`, `--mask-block-size` and
`--kernel-options` for compiled Flex diagnostic cases. `--compile-scope` selects
`kernel` (default, compiling only `flex_attention`) or `module` (compiling the
bound QKV projection/reshape, raw FlexAttention call and output reshape/projection
as one `fullgraph=True` region). The wrapper prepares and caches its BlockMask
before entering that region. Defaults remain `default`, `kernel`, 128 and `{}`;
default case IDs are unchanged. Tuned compiled cases get a config and scope
suffix in their ID. Eager and FP64 cases always report eager,
uncompiled Flex and block size 128. `flex_triton` always uses the TRITON
backend; another `BACKEND` in `--kernel-options` is rejected. Kernel option
names/values are checked by the accuracy harness inside the worker against the
installed PyTorch build.

These commands reuse the canonical fixture and FP64 oracle from the verified
profile, but create fresh output directories. They preserve the existing
five warmups, 30 timed repetitions and three memory samples. Run from the repo
root in PowerShell; persistent compiler caches remain under
`attention/.cache/`. The command strings use an empty JSON object, avoiding
PowerShell single-quote JSON escaping inside Docker's `bash -lc` argument.
The saved profile assets are reused for the profile command. The accuracy
command creates its own canonical pretrained weights/input/upstream values and
retains the strict FP64 gate; it does not claim fixture identity with the
profile. FP32 remains a diagnostic. The prior 32-block FP32 results did not
show a warmed speedup over NATTEN.

```powershell
$dockerArgs = @('run', '--rm', '--gpus', 'all', '--mount', "type=bind,source=$((Get-Location).Path),target=/workspace,readonly", '--mount', "type=bind,source=$((Get-Location).Path)/attention,target=/workspace/attention", '-w', '/workspace', '-e', 'TORCH_HOME=/workspace/attention/.cache/torch', '-e', 'TORCHINDUCTOR_CACHE_DIR=/workspace/attention/.cache/inductor', '-e', 'TRITON_CACHE_DIR=/workspace/attention/.cache/triton', '-e', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0', '--entrypoint', 'bash', 'stephand1993/weiss:26.07-py3-natten0175', '-lc')
$assets = 'attention/results/profile_20261206_150515'
docker @dockerArgs "python attention/profile_nat_mini.py --reuse-assets $assets --output-dir attention/results/profile_fp32_default128_baseline --precisions float32 --implementations natten_gemm,flex_triton --compile-mode default --mask-block-size 128 --kernel-options '{}'"
docker @dockerArgs "python attention/full_nat_mini_flex.py --weights pretrained --seed 20261206 --report-dtypes float32 --backend TRITON --compile-mode default --mask-block-size 128 --kernel-options '{}' --output attention/results/accuracy_fp32_default128.json"
```

## Compare kernel and module compile scopes at block size 64

Use fresh output directories for the NATTEN plus default-kernel baseline and
module-scope profile. Both profiles reuse the saved fixture and oracle and keep
five warmups, 30 timed repetitions and three memory samples. The accuracy run
uses its own canonical pretrained weights, inputs and upstream gradient while
retaining the strict FP64 gate; it does not claim fixture identity with either
profile. FP32 results are diagnostic. The existing block-32 GPU result did not
show a warmed speedup over NATTEN, so this is a comparison candidate rather
than an expected performance win.

```powershell
docker @dockerArgs "python attention/profile_nat_mini.py --reuse-assets $assets --output-dir attention/results/profile_fp32_compile_scope_kernel64 --precisions float32 --implementations natten_gemm,flex_triton --compile-mode default --compile-scope kernel --mask-block-size 64 --kernel-options '{}'"
docker @dockerArgs "python attention/profile_nat_mini.py --reuse-assets $assets --output-dir attention/results/profile_fp32_compile_scope_module64 --precisions float32 --implementations flex_triton --compile-mode default --compile-scope module --mask-block-size 64 --kernel-options '{}'"
docker @dockerArgs "python attention/full_nat_mini_flex.py --weights pretrained --seed 20261206 --report-dtypes float32 --backend TRITON --compile-mode default --compile-scope module --mask-block-size 64 --kernel-options '{}' --output attention/results/accuracy_fp32_compile_scope_module64.json"
```

Run compiled Flex with autotune at block size 128 in a fresh directory, then
run the matching accuracy check. The accuracy command retains the eager FP64
gate; these settings apply only to its FP32 diagnostic.

```powershell
docker @dockerArgs "python attention/profile_nat_mini.py --reuse-assets $assets --output-dir attention/results/profile_fp32_autotune128 --precisions float32 --implementations flex_triton --compile-mode max-autotune-no-cudagraphs --mask-block-size 128 --kernel-options '{}'"
docker @dockerArgs "python attention/full_nat_mini_flex.py --weights pretrained --seed 20261206 --report-dtypes float32 --backend TRITON --compile-mode max-autotune-no-cudagraphs --mask-block-size 128 --kernel-options '{}' --output attention/results/accuracy_fp32_autotune128.json"
```

Compare default compile mode at block size 64 with a fresh profile and matching
accuracy check:

```powershell
docker @dockerArgs "python attention/profile_nat_mini.py --reuse-assets $assets --output-dir attention/results/profile_fp32_default64 --precisions float32 --implementations flex_triton --compile-mode default --mask-block-size 64 --kernel-options '{}'"
docker @dockerArgs "python attention/full_nat_mini_flex.py --weights pretrained --seed 20261206 --report-dtypes float32 --backend TRITON --compile-mode default --mask-block-size 64 --kernel-options '{}' --output attention/results/accuracy_fp32_default64.json"
```

Optional autotune at block size 64:

```powershell
docker @dockerArgs "python attention/profile_nat_mini.py --reuse-assets $assets --output-dir attention/results/profile_fp32_autotune64 --precisions float32 --implementations flex_triton --compile-mode max-autotune-no-cudagraphs --mask-block-size 64 --kernel-options '{}'"
docker @dockerArgs "python attention/full_nat_mini_flex.py --weights pretrained --seed 20261206 --report-dtypes float32 --backend TRITON --compile-mode max-autotune-no-cudagraphs --mask-block-size 64 --kernel-options '{}' --output attention/results/accuracy_fp32_autotune64.json"
```







