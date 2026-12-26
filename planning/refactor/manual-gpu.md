# Optional GPU checks for Stephan

Run on your own machines whenever convenient. This checklist has no issue ID, dependencies or completion deadline. Agents can finish the refactor without these results.

1. Note the revision, device, PyTorch version and precision. Use the same model, weights, tile size and input for each comparison.
2. After T03 establishes the selectors, run `python -m pytest -ra -m cuda` for CUDA checks. Include supported mixed precision and compilation cases. Check collected and skipped counts.
3. On a compatible installation, set `LIGHTSTREAM_REQUIRE_NATTEN=1` for the real backend run and use `python -m pytest -ra -m natten`. A skipped backend is unverified.
4. Use the existing examples to compare outputs, gradients, tile placement and counts, preparation cost, throughput and peak memory with prior behavior.

The test guide delivered by T41 owns the final commands. Report any observed regression with the command, revision and affected case so it can be investigated independently.
