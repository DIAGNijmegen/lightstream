# Working on Lightstream

Lightstream runs PyTorch models over overlapping tiles. Each final output position has one owner. Input gradients can receive contributions from several tiles.

## Refactor entry point

For orchestration, follow the [tutorial](planning/refactor/tutorial.md). On every authorized start or resume, reconcile [tracker #373](https://github.com/DIAGNijmegen/lightstream/issues/373), live dependencies, PRs and the current `refactor` revision before dispatch. The [prompts](planning/refactor/prompts/start.md) are templates. Only act on the role and permissions the user actually grants.

Read the [approved specification](planning/refactor/plan.md) and [handoff](planning/refactor/README.md). Use the [test inventory](planning/refactor/test-inventory.md) for existing behavior. The [orchestration guide](planning/refactor/orchestration.md) explains assignment, dependencies and integration. These files alone do not authorize execution or GitHub changes.

For assigned work, read the parent and acceptance checks. Confirm prerequisites landed on the target branch. Coordinate shared paths with the orchestrator. Surface conflicts with settled interfaces, supported behavior or mathematical assumptions before changing a decision.

## Local skills

Open the relevant guides. They work as plain Markdown for other clients.

- [Analytical geometry](.agents/skills/analytical-geometry/SKILL.md) covers FX, geometry, registration and cache contracts.
- [Streaming engine](.agents/skills/streaming-engine/SKILL.md) covers installation, planning, callbacks and replay.
- [Numerical equivalence](.agents/skills/numerical-equivalence/SKILL.md) covers reference checks and diagnosis.
- [Testing](.agents/skills/testing/SKILL.md) covers migration and CI.
- [Documentation](.agents/skills/documentation/SKILL.md) covers MkDocs and public guidance.

## Review expectations

- Keep supported APIs, specialized autograd, optimizer bindings and examples working. Preserve analytical formulas. No silent measured fallback, benchmark infrastructure or interactive playground.
- Use four spaces, descriptive names, explicit imports and NumPy-style docstrings. Explain units, ownership and non-obvious constraints.
- Include focused tests and reader-facing guidance with each change. Track displaced checks. Never relax tolerances or remove a failing test to get a green run.
- Run checks from the repository root. Full suite command is `python -m pytest -ra`. CPU-only default selection is a target until T03 lands. Build docs with `python -m mkdocs build --strict`. GPU verification is manual and owned by Stephan. Never gate refactor work, integration or completion on GPU access or evidence.
- Report changed behavior, paths, commands, results, skips and unresolved risks. Stephan owns manual performance and previous-tiling comparisons.
