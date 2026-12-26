---
name: analytical-geometry
description: Use when changing Lightstream FX tracing, spatial operators, registration, analytical plans or cache validation.
---

# Lightstream analytical geometry

Read [the specification](../../../Lightstream_Refactor_Plan.md) §§4–6. Trace one call with hand-computed expectations before generalizing.

- Bind positional and keyword operands, constants, repeated inputs and public paths. A reused module can have distinct call sites. Reject unsupported aliasing before installing a layer.
- Keep local forward math with backward dependencies. Merge aligned inputs by intersecting validity. Graph traversal unions downstream requirements. Never propagate into scalar constants.
- Origin is twice the input coordinate. Borders refer to positions on the relevant grid. Convolution replay uses input-relative stride. Keep pre- and post-resampling coordinates separate.
- Expect valid widths 30, 28 and 26 for three padded stride-one 3 × 3 convolutions on an interior 32 × 32 tile. Exercise a real edge, shifted tile and incompatible alignment periods.
- Trace even on cache hits. Derive public paths and internal reducer groups separately. Check topology changes with identical module types. Reject missing provider versions, avoid real image probes and test custom sizing after decoding.
