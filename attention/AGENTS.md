# Attention experiments

Read `README.md` before working here; it records the agreed scope, current
milestone, evidence and next action.

- Work on one milestone at a time. Current scope: full non-streaming NAT-Mini,
  batch one, 224x224, evaluation mode with autograd enabled. The primary
  correctness comparison is eager native FlexAttention FP64 against the
  configured unfused NATTEN FP64 reference. Preserve the existing
  `--natten-reference gemm` default; `naive` remains an explicit option.
- Use Luna for coding and test execution; SOL coordinates and reviews evidence.
- Keep experimental code, notes, reports and generated artifacts in this
  directory. Do not connect experiments to production code until requested.
- Keep Flex independent of importing `lightstream` or NATTEN. The harness may
  load the repository NAT reference directly.
- Record commands, environment, assumptions and observed outcomes. Distinguish
  source inspection, CPU checks and CUDA checks.
- Keep normal CLI output human-readable; save detailed JSON reports under
  `results/` and provide CSV/Markdown summaries beside each report. Never print
  a full metrics dictionary or report JSON on normal command paths.
- Do not mark the FP64 milestone complete until output, input gradient, every
  parameter gradient and an SGD delta pass their documented thresholds. Keep
  actual double tensors intact during comparisons; never cast them back to
  single precision for checking.
- FP32 compiled TRITON and optional AMP reports are separate, non-gating
  diagnostics. Their failures or unsupported operations do not change the
  primary FP64 result.
- Update the current status and next action in `README.md` after meaningful
  work. Preserve older FP32 results as historical evidence.
- The current RTX 3090 warmed profile is recorded at
  `results/profile_20261206_150515/profile.json` and its Markdown/CSV siblings.
  Treat only the two FP64 cases as tolerance gates; lower-precision rows are
  diagnostic drift. RTX 40/50 coverage and streaming remain future work.
- This directory is disposable. Do not make production code depend on it.
