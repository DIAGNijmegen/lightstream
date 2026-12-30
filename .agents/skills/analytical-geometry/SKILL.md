---
name: analytical-geometry
description: Use when changing Lightstream FX tracing, spatial operators, registration, analytical plans or cache validation.
---

# Lightstream analytical geometry

**[E12 corrections](../../../planning/refactor/plan.md#e12-corrections).** Retire keep-module overrides. Use registry leaf=True for custom boundaries and preserve module_configuration, version and cache identity through copies. Share pointwise activation rules. Keep BatchNorm geometry independent of tile statistics. Avoid discarded trusted bindings while preserving strict external validation.

**[E11 final contract](../../../planning/refactor/plan.md#e11-final-contract).** Intersect reducer-group crops, union replay dependencies and check resampling phases for native merges. Register tracing, configuration and cache identity together with direct and decorator APIs. Derive the exact minimum square analytically, separate from origin alignment. Retire the proof-of-concept evaluator and StreamingMerge. Preserve backward propagation and strict FX cache validation.

Read [the specification](../../../planning/refactor/plan.md) §§4–6. Trace one call with hand-computed expectations before generalizing.

- Bind positional and keyword operands, constants, repeated inputs and public paths. A reused module can have distinct call sites. Reject unsupported aliasing before installing a layer.
- Keep local forward math with backward dependencies. Merge aligned inputs by intersecting validity. Graph traversal unions downstream requirements. Never propagate into scalar constants.
- Origin is twice the input coordinate. Borders refer to positions on the relevant grid. Convolution replay uses input-relative stride. Keep pre- and post-resampling coordinates separate.
- Expect valid widths 30, 28 and 26 for three padded stride-one 3 × 3 convolutions on an interior 32 × 32 tile. Exercise a real edge, shifted tile and incompatible alignment periods.
- Trace even on cache hits. Derive public paths and internal reducer groups separately. Check topology changes with identical module types. Reject missing provider versions, avoid real image probes and test custom sizing after decoding.
