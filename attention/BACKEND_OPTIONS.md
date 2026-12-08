# NAT-Mini attention options

## Active correctness path

The active scope is full non-streaming NAT-Mini, batch one, 224x224, evaluation
mode with autograd enabled. The primary result compares eager native
FlexAttention FP64 with the configured unfused NATTEN FP64 reference (GEMM by default), using identical
canonical FP32 weights and inputs converted to double. It checks outputs, input
gradient, every parameter gradient (including RPB) and one SGD delta. Actual
double tensors must remain double throughout comparisons.

The bounds are `rtol=1e-8, atol=1e-10` for outputs, input and all parameter
gradients, and `rtol=1e-8, atol=1e-12` for SGD delta. FP64 is always eager
native FlexAttention. There is no fused FP64 implementation or custom FP64
kernel. The full primary check is the gate; a standalone attention-layer check
is only a bounded diagnostic.

## Lower precision reports

By default, the harness also reports compiled FP32 TRITON results. Backend TRITON and compile mode default apply to lower precision reports only. Optional
`--report-dtypes float16` runs CUDA autocast with FP32 master weights and no loss
scaling. These lower precision results are separate and non-gating relative to
FP64. `--report-dtypes` accepts zero or more values from `float32` and
`float16`; bare `--report-dtypes` disables lower precision reports. Unsupported
and non-finite reports are labeled individually. Overall exit status is driven
only by primary FP64 failure.

Backend, compile-mode, kernel-option, mask-size and scaling arguments are
relevant only to the lower precision diagnostics; they cannot change the primary
FP64 eager path. The existing NATTEN `gemm` default is preserved; `naive` remains
an explicit option. Do not conflate reference routes or use
one to overwrite another report.

## Diagnostic knobs

| Setting | Guidance |
| --- | --- |
| `--backend` | Chooses a Flex backend for lower precision diagnostics. TRITON is the default compiled FP32 comparison. Unsupported choices are reported as diagnostic status, not as FP64 failure. |
| `--compile-mode` | Applies to compiled lower precision checks only. The FP64 primary is always eager. |
| `--kernel-options` | Supplies JSON fields accepted by the installed FlexKernelOptions for lower precision paths. Vary one field at a time and preserve each report. |
| `--mask-block-size` | Controls BlockMask granularity, distinct from kernel tile sizes. Check neighborhood boundary behavior after any change. |
| `--qk-scaling` | Selects scaling placement in lower precision runs; mathematically equivalent placements may round differently. |
| `--natten-reference` | `gemm` remains the default primary reference; `naive` is explicitly selectable. Full FP64 forward, backward and rounded SGD update checks now pass. Historical FP32 evidence found a precision difference in this installed GEMM route. |

Verified results: [random weights](results/full_nat_mini_fp64_random.json) completed FP32/TRITON and FP16/AMP diagnostics; [pretrained weights](results/full_nat_mini_fp64_pretrained.json) completed FP32/TRITON. These are difference reports, not lower-precision acceptance gates. The [optional FLASH report](results/full_nat_mini_fp64_flash_optional.json) passed primary FP64 but recorded a non-gating diagnostic error because CuTe/FlashAttention is unavailable.

The accuracy harness remains a correctness diagnostic. A separate warmed
full-model profile has now established the RTX 3090 batch-one baseline; streaming
and production integration remain deferred.

## Report formats

The driver prints short tables for full accuracy, attention-layer and RPB
indexing commands. It writes the unchanged detailed JSON schema alongside a
CSV and Markdown summary. Default filenames include a unique UTC timestamp in
`attention/results/`; an explicit `--output PATH` determines all three file
stems. Lower-precision diagnostic status is informational and does not claim
that the row meets FP64 bounds. `--verbose` shows a compact distribution of
parameter-gradient differences and the five largest entries. `--list-options`
is a readable table rather than JSON output.

## Verified warmed profile

The [latest profile report](results/profile_20261206_150515/profile.json) covers
all eight NATTEN GEMM, eager Flex and compiled TRITON cases across FP64, FP32
and FP16 AMP, using the same pretrained model and inputs. It ran five warmups,
30 timed samples and three memory samples per fresh worker. The full values and
the exact device-time and wall-time definitions are in the [profile summary](results/profile_20261206_150515/profile.md).

Both FP64 cases passed full oracle checks. The six lower-precision rows had
complete finite gradients but are reported as diagnostic drift against FP64;
they do not claim to meet FP64 tolerances. Compiled FP32 measured 29.640 ms
total wall time versus 23.023 ms for NATTEN GEMM, with 235.78 MiB allocated
versus 237.12 MiB. FP16 AMP measured 33.983 ms versus 33.350 ms and 212.05 MiB
versus 220.02 MiB. Thus this run showed modest allocator-memory reductions but
no warmed speedup. Flex eager was substantially slower and used more memory.
The compiled FP32 trace captured 75 kernel events, including six distinct
attention kernel names. Only RTX 3090 is validated; RTX 40-series and
RTX 50-series still need separate runs.

## Environment limits

The current GPU image reports NVIDIA PyTorch
`2.13.0a0+9186a08b2c.nv26.07`, NATTEN 0.17.5, and RTX 3090. It is a prerelease
build, not stable PyTorch 2.13.0. Installed NATTEN metadata points to a local
build without a source commit. Historical FP32 reports are preserved as
historical findings and do not verify the current FP64 gate. Record actual
runtime versions and dispatch for every new run.







