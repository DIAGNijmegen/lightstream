---
name: documentation
description: Use for Lightstream MkDocs pages, geometry walkthroughs, extension recipes, generated API references or NumPy docstrings.
---

# Lightstream documentation

**[E12 corrections](../../../planning/refactor/plan.md#e12-corrections).** Document registry leaf boundaries instead of keep overrides, fixed BatchNorm, current reference conversion, retired methods and numerical verdicts. Distinguish the historical T48 record from F08 evidence. Stephan alone approves T49.

**[E11 final contract](../../../planning/refactor/plan.md#e11-final-contract).** Document direct and decorator registration, exact minimum sizing, frozen BatchNorm, channel-only normalization, retired imports and serialization implications. Provide runnable factory and example commands for Stephan with prerequisites and device limits. Require CUDA for NATTEN and prevent neighborhood attention CPU fallback.

Read [the specification](../../../planning/refactor/plan.md) §9. Verify signatures on the integration branch.

- Show a complete example before explaining internals. Link architecture, worked numbers and API. State coordinates, units, boundary assumptions and lifetime. Explain the difference between public outputs and reducer payloads.
- Use current Material navigation, MathJax, static diagrams and mkdocstrings. Avoid duplicating generated signatures. Keep tutorials consistent with optional dependencies. Exclude the interactive playground.
- Review example imports against the public API without running them. Cross-check the CNN walkthrough with independent mathematical expectations.
- Stephan owns builds and execution. Provide the owner command `python -m mkdocs build --strict` and review source links, equations and figures statically. Follow the [execution policy](../../../planning/refactor/orchestration.md#execution-policy).
