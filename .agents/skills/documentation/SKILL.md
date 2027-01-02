---
name: documentation
description: Use for Lightstream MkDocs pages, geometry walkthroughs, extension recipes, generated API references or NumPy docstrings.
---

# Lightstream documentation

Describe registry leaf boundaries, direct and decorator registration, exact minimum sizing, frozen BatchNorm, channel-only normalization and reference conversion. For retired imports or methods, document the replacement and serialization implications. Link the [owner decision](../../../planning/refactor/verification.md#final-owner-decision) when describing historical verification.

Give Stephan complete factory and example commands with prerequisites, device limits and numerical criteria. Require CUDA for NATTEN and prevent CPU fallback. Distinguish diagnostic REVIEW from a checked PASS.

Read [the specification](../../../planning/refactor/plan.md) §9. Verify signatures at the revision being documented.

- Show a complete example before explaining internals. Link architecture, worked numbers and API. State coordinates, units, boundary assumptions and lifetime. Explain the difference between public outputs and reducer payloads.
- Use current Material navigation, MathJax, static diagrams and mkdocstrings. Avoid duplicating generated signatures. Keep tutorials consistent with optional dependencies. Exclude the interactive playground.
- Review example imports against the public API without running them. Cross-check the CNN walkthrough with independent mathematical expectations.
- Stephan owns builds and execution. Provide the owner command `python -m mkdocs build --strict` and review source links, equations and figures statically. Follow the [execution policy](../../../planning/refactor/orchestration.md#execution-policy).
