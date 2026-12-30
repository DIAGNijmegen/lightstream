---
name: testing
description: Use to migrate or review Lightstream tests, CI selection, inventory dispositions and CPU versus optional backend coverage.
---

# Lightstream testing

**[E12 corrections](../../../planning/refactor/plan.md#e12-corrections).** Cover real public preparation through FX, fresh and strict cache paths and changed configuration. Mocks alone cannot establish factory behavior. Migrate saliency and layer assertions before retiring helpers. Record selector changes for Sol. Keep full examples manual.

**[E11 final contract](../../../planning/refactor/plan.md#e11-final-contract).** Cover grouped crops, raw merges, exact sizing, registry invalidation, pinned BatchNorm and channel gradients. Preserve meaningful assertions when retiring wrapper tests. Record dispositions and report selector changes to Sol. Keep full comparison examples outside pytest and CI for Stephan.

For migration, locate affected entries in [the inventory](../../../planning/refactor/test-inventory.md) by file or symbol. Track each affected old file and function, expected outcome, device, destination and disposition. A parametrized definition may cover several guarantees.

- Verify a migrated assertion detects the corresponding bad behavior. Replace checks of deleted probes with geometry or restoration cases where they protect real behavior.
- Write tests and inspect them statically. Stephan owns execution except for the [v2 listener](../../../planning/refactor/interactive-gpu.md) explicitly authorized for Sol. Workers never dispatch. Identify one relevant group or an uncovered risk. Never run neural networks on CPU, especially NATTEN. Follow moved paths through the coverage map. Empty selections and all-skipped jobs cannot prove success.
- Review markers and device selection in source. Flag CPU fallback and automatic CI triggers.
- Follow the [execution policy](../../../planning/refactor/orchestration.md#execution-policy). Do not wait for owner results. Keep LIGHTSTREAM_REQUIRE_NATTEN=1 for his explicit real-backend checks only. Pair moved tests with CI path updates. Check two-worker Gloo errors on both ranks with bounded timeouts.
- Report proposed owner commands, expected outcomes and unverified behavior.
