---
name: numerical-equivalence
description: Use for Lightstream streamed-versus-PyTorch output, gradient, saliency and optimizer checks or diagnosing numerical discrepancies.
---

# Lightstream numerical equivalence

**[E12 corrections](../../../planning/refactor/plan.md#e12-corrections).** Use REVIEW for diagnostic-only differences. Require explicit satisfied criteria for PASS. Preserve failures and strict exit behavior. Track five NATTEN discrepancies separately until owner evidence resolves them. No listener or retries.

**[E11 final contract](../../../planning/refactor/plan.md#e11-final-contract).** Use identical frozen BatchNorm on both paths. Compare input and trainable channel parameter gradients across shifted seams and repeated contributions. Record unexplained discrepancies for Stephan. He judges shipped examples separately. Pending evidence cannot justify replacing specialized gradients.

Write tests without executing them. Follow the [execution policy](../../../planning/refactor/orchestration.md#execution-policy). Never run neural networks on CPU, especially NATTEN. Build the oracle from an independent unmodified model. Use identical input values, weights, mode, precision and upstream gradients. Preserve parameter sharing within each copy.

1. Prefer small deterministic cases in double precision where supported. Compare paths, shapes and dtype before values. Record tolerances and their numerical rationale.
2. Compare gradients per input and named parameter. Distinguish absent gradients from zeros. Check identity and one optimizer update when installation matters.
3. Exercise an odd rectangle, shifted last tile, empty mask and shared branches. For saliency distinguish unwritten coordinates from valid zeros.
4. Locate the first bad head, maximum absolute and relative discrepancy and position. Check coordinate phase, ownership and missing additions before changing arithmetic. Do not mask failures with looser tolerances.
5. Use the [FP64 tile matrix and diagnostics](../../../tests/README.md#fp64-verification). Include near-tile, irregular, double and larger inputs with multiple valid tile sizes. Only Sol with a fresh [v2 handoff](../../../planning/refactor/interactive-gpu.md) may dispatch a bounded group. Stephan handles all other checks including AMP, NATTEN, timing and old tiling comparisons. Record unverified cases without blocking refactor work or closure.
