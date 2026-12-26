---
name: documentation
description: Use for Lightstream MkDocs pages, geometry walkthroughs, extension recipes, generated API references or NumPy docstrings.
---

# Lightstream documentation

Read [the specification](../../../Lightstream_Refactor_Plan.md) §9. Verify signatures on the integration branch.

- Show a complete example before explaining internals. Link architecture, worked numbers and API. State coordinates, units, boundary assumptions and lifetime. Explain the difference between public outputs and reducer payloads.
- Use current Material navigation, MathJax, static diagrams and mkdocstrings. Avoid duplicating generated signatures. Keep tutorials consistent with optional dependencies. Exclude the interactive playground.
- Run examples with the documented public imports. Cross-check the CNN walkthrough with independent mathematical expectations.
- From the repository root run python -m mkdocs build --strict with the docs extra installed. Inspect rendered figures, equations, links and generated entries. Report pre-existing failures separately. Building locally confers no publishing permission.
