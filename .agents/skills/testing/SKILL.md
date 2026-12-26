---
name: testing
description: Use to migrate or review Lightstream tests, CI selection, inventory dispositions and CPU versus optional backend coverage.
---

# Lightstream testing

Read [the inventory](../../../planning/refactor/test-inventory.md). Track each old file and function, expected outcome, device, destination and disposition. A parametrized definition may cover several guarantees.

- Verify a migrated assertion detects the corresponding bad behavior. Replace checks of deleted probes with geometry or restoration cases where they protect real behavior.
- Run the focused selection and then python -m pytest -ra when feasible. Follow moved paths through the coverage map. Empty selections and all-skipped jobs cannot prove success.
- Check collection before relying on markers. The baseline uses cuda_integration. T03 establishes plain CPU runs and explicit GPU selection even on CUDA hosts.
- Stephan owns optional GPU verification. Do not wait for GPU results or require a GPU runner. Keep LIGHTSTREAM_REQUIRE_NATTEN=1 for his explicit real-backend checks only. Pair moved tests with CI path updates. Check two-worker Gloo errors on both ranks with bounded timeouts.
- Report command, collected counts, outcomes, missing prerequisites and remaining unverified behavior.
