# Natformer attention experiments

## Goal and working agreement

Replace the NAT backbone's NATTEN attention with native PyTorch FlexAttention,
preserving pretrained weights, neighborhood semantics, learned relative
positional bias (RPB), input and parameter gradients, and optimizer updates.
Keep experiments here so they can be independently reproduced. The eventual Flex path must work without NATTEN installed; the validation harness may load NATTEN only as its oracle. Required GPU coverage is RTX 30-series (Ampere), RTX 40-series (Ada) and RTX 50-series (Blackwell), with each tested GPU recorded separately. Only the RTX 3090 has been validated so far. Production
integration is a later milestone.

Work one milestone at a time. The active milestone is full non-streaming
NAT-Mini at batch one and 224x224, evaluation mode with autograd enabled. Its
primary correctness default is full native FlexAttention FP64 versus the
configured unfused NATTEN FP64 reference. The existing `--natten-reference
gemm` default is preserved; `naive` remains an explicit alternative. The
installed build's FP64 GEMM route was previously exercised for forward, but its
Use identical canonical FP32 weights and
inputs converted to double, and compare outputs, input gradients, all parameter
gradients and an SGD delta. Preserve double tensors in the checks.

FP32 compiled TRITON reports are useful secondary diagnostics, reported
separately and non-gating against FP64. Optional `--report-dtypes float16` uses
FP32 master weights and CUDA autocast without loss scaling; it is also
non-gating. Existing backend, compile and tuning arguments apply to lower
precision diagnostic reports only. FP64 always uses eager native Flex; there is
no fused FP64 path or custom FP64 kernel. Unsupported and non-finite lower
precision runs receive their own status, and only a primary FP64 failure makes
the overall run fail.

The requested FP64 bounds are output/input/all-parameter-gradient
`rtol=1e-8, atol=1e-10`, and SGD delta `rtol=1e-8, atol=1e-12`. `--report-dtypes`
accepts zero or more of `float32` and `float16`; omitting values explicitly
disables lower-precision reports. The bare option therefore runs only the
primary FP64 check. With no option, the default lower-precision report is
FP32.

## Roadmap and status

| Milestone | Outcome | Status |
| --- | --- | --- |
| 1. NATTEN NAT-Mini baseline | Full 224x224 evaluation/autograd workload; establish reference output and backward behavior. | Historical FP32 baseline passed on RTX 3090; FP64 reference baseline completed. |
| 2. Full-model FP64 equivalence | Eager native FlexAttention versus configured NATTEN FP64 reference; compare output, input and every parameter gradient, and SGD delta. | Passed for random and pretrained weights on RTX 3090; see reports below. |
| 3. Lower-precision diagnostics | Report compiled FP32 TRITON separately; optionally report FP16 CUDA autocast with FP32 master weights. | Random FP32/TRITON and FP16/AMP completed; pretrained FP32 completed. Added opt-in `--compile-scope module` alongside unchanged `kernel` default; GPU comparison pending. |
| 4. Streaming and performance | Establish a warmed full-model profile before streaming work. | Pretrained eight-case profile captured on RTX 3090; streaming remains not started. |

The RTX 3090 test image is `stephand1993/weiss:26.07-py3-natten0175` and is
already local. Observed environment: NVIDIA PyTorch
`2.13.0a0+9186a08b2c.nv26.07`, NATTEN 0.17.5, RTX 3090. NATTEN metadata
describes a local `/tmp/NATTEN` build without a VCS commit, so the installed
version does not establish that it came from the repository's pinned source
revision. Record this limitation in numerical reports.

The current driver passes the primary FP64 checks for random and pretrained weights on the RTX 3090. Both reports include all 253 parameter gradients (including 18 RPB tensors), the input gradient, 259 forward/stage/gradient comparisons and actual rounded SGD deltas. Random-weight FP32/TRITON and FP16/AMP diagnostics completed; pretrained FP32/TRITON completed. See [random report](results/full_nat_mini_fp64_random.json) and [pretrained report](results/full_nat_mini_fp64_pretrained.json). The [optional FLASH report](results/full_nat_mini_fp64_flash_optional.json) passed primary FP64; its lower precision diagnostic errored because CuTe/FlashAttention is unavailable. The [baseline-only report](results/natten_fp64_baseline_only.json) is not a full parity result.
The historical FP32 reports below remain historical. They are not FP64 results
and do not establish the active milestone:

- [Historical strict random FP32/TRITON, naive reference](results/full_nat_mini_flex_triton_fp32_natten_naive_strict.json): output, gradients and SGD delta passed its then-current FP32 checks.
- [Historical pretrained FP32/TRITON, naive reference](results/full_nat_mini_flex_triton_fp32_pretrained_natten_naive.json): forward/backward passed, but one SGD delta differed by one FP32 ULP and overall status was failure.
- [Historical strict FP32/GEMM comparison](results/full_nat_mini_flex_triton_fp32_natten_gemm_ieee.json): failed some comparisons; a layer diagnostic found a precision difference in this installed GEMM route.
- [RPB indexing oracle](results/rpb_indexing_oracle.json): established NATTEN's `key_position - query_position + kernel_size - 1` convention.

See [RUNNING.md](RUNNING.md) for reproducible PowerShell/Docker commands and
[BACKEND_OPTIONS.md](BACKEND_OPTIONS.md) for the scope of primary and
diagnostic paths. The harness preserves `--natten-reference gemm` as its
default; `naive` remains explicitly selectable. The historical FP32 GEMM failure applies only to its FP32 comparison; the current full-model FP64 GEMM reports pass.

## Environment and audit

The repository pins PyTorch 2.13.0 and NATTEN source commit
`0a6a3df544fe478e97bdd77e92fd3ec14cf43cff` (package version 0.17.5). Runtime
dispatch must be recorded: package version alone does not identify which
kernels ran. NATTEN fused RPB backward is not used for the primary reference.

The dependency-free environment audit can be run from the repository root:

```console
python attention/audit_environment.py --output attention/results/local_audit.json
```

It records source hashes, dependency pins, RPB constructor settings, package
metadata and available GPU information. It does not import Lightstream, install
packages, download weights or execute model kernels.

The standalone learned-bias probe is an auxiliary capability check, not an
implementation of NAT and not evidence for the full-model milestone. Keep its
results separate from full-model correctness.

## Human-readable reports

Normal command output is a compact table; it never prints the detailed JSON
report. Full accuracy runs save a detailed JSON report plus matching CSV and
Markdown summaries under `attention/results/` using a unique UTC timestamp when
`--output` is omitted. When `--output PATH` is supplied, CSV and Markdown files
use the same path stem. Layer and RPB checks follow the same save rules.
`--list-options` prints a readable options table and does not dump provenance
JSON. Lower-precision rows are labeled as non-gating diagnostics; their status
does not imply they meet FP64 tolerances. Use `--verbose` for a compact
parameter-gradient error distribution and up to five largest parameter
differences. Unexpected top-level errors print one concise reason and save a
one-line detail log under `attention/results/`.

## Verified warmed full-model profile

The first complete pretrained profile is saved in [profile JSON](results/profile_20261206_150515/profile.json), with its [CSV](results/profile_20261206_150515/profile.csv), [Markdown summary](results/profile_20261206_150515/profile.md), per-case logs, and the traced FP32/TRITON kernel record. All eight configurations completed on the RTX 3090 with the same pretrained weights, batch-one 224×224 evaluation workload, input, and upstream gradient. Each case used five warmups, 30 timed repetitions, and three memory samples in a fresh worker. Both FP64 cases passed the oracle checks with all 254 gradients present (input plus 253 parameter gradients), no missing or non-finite gradients, and the actual rounded SGD delta included. The six FP32/AMP rows completed with finite, complete gradients; they are numerical diagnostics against FP64, not FP64-tolerance passes.

Forward and backward columns below are CUDA event device time; backward includes loss construction. Total is synchronized wall time. Peak allocated is PyTorch allocator memory, not total device VRAM. First-call time includes first-use mask, compile/cache-load, and full forward/loss/backward costs, so the warmed totals are the comparable performance values.

| Precision | Implementation | Warm forward (ms) | Warm backward + loss (ms) | Warm total wall (ms) | Peak allocated (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| FP64 | NATTEN GEMM | 26.722 | 72.785 | 104.520 | 456.48 |
| FP64 | Flex eager | 419.693 | 872.424 | 1360.296 | 2207.46 |
| FP32 | NATTEN GEMM | 8.602 | 13.293 | 23.023 | 237.12 |
| FP32 | Flex eager | 415.991 | 840.773 | 1314.672 | 1643.40 |
| FP32 | Flex compiled TRITON | 10.504 | 17.185 | 29.640 | 235.78 |
| FP16 AMP | NATTEN GEMM | 12.250 | 19.320 | 33.350 | 220.02 |
| FP16 AMP | Flex eager | 472.985 | 811.358 | 1372.608 | 1667.29 |
| FP16 AMP | Flex compiled TRITON | 12.672 | 19.268 | 33.983 | 212.05 |

In this run, compiled FP32 took 29.640 ms versus 23.023 ms for NATTEN and used 0.6% less allocated memory. FP16 AMP took 33.983 ms versus 33.350 ms and used 3.6% less allocated memory. These measurements show no warmed speedup for compiled Flex in this workload. Flex eager was substantially slower and used more memory. The FP32/TRITON trace recorded 75 kernel events, including six distinct attention kernel names. Only the RTX 3090 is validated; RTX 40-series and RTX 50-series coverage is still required. Streaming and production integration remain later work.









## Next action

Spatial token reordering was evaluated with the reproducible stdlib-only CPU model in [spatial-ordering results](results/spatial_order_analysis/spatial_order_analysis.md). It found no strict scheduled-work reduction at any NAT-Mini stage, so the Flex wrapper and profiler retain row order and no spatial GPU run is warranted for these candidates. See [RUNNING.md](RUNNING.md) for the command, assumptions and limits. The next comparison is the documented fresh block-64 FP32 kernel-scope baseline versus module-scope profile plus the matching strict-FP64 accuracy report; no module-scope GPU result exists yet. Any further spatial layouts need a separate cost analysis and plan before GPU work.
