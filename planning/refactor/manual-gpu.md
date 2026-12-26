# Optional GPU checks for Stephan

Run on your own machines whenever convenient. This checklist has no issue ID, dependencies or completion deadline. Agents can finish the refactor without these results.

1. Note the revision, device, PyTorch version and precision. Use the same model, weights, tile size and input for each comparison.
2. Follow the [manual guide](../../MANUAL_CHECKS.md) for your revision, including CUDA preflight and explicit GPU selections. Never run a model on CPU. Include supported mixed precision and compilation cases when safe selectors exist.
3. Use the strict real NATTEN smoke selection in section 4 of the guide. A skipped backend is unverified.
4. Use existing GPU-only examples to compare outputs, gradients, tile placement and counts, preparation cost, throughput and peak memory with prior behavior.

Report regressions using section 6 of the manual guide. Include the command, revision, affected case and last known pass if available.
