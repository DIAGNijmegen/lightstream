# Working on Lightstream

Lightstream runs PyTorch models over overlapping tiles. Each final output position has one owner. Input gradients can receive contributions from several tiles.

## Start with the requested change

Inspect the task, affected paths and applicable local instructions. Read only the relevant skill sections and source, then expand for dependencies or risk. Reuse unchanged context, batch independent reads and prefer a small direct fix. Only act within the permissions the user grants. For assigned work, confirm the parent outcome, acceptance criteria and prerequisites on the target branch. Coordinate shared paths before editing.

The [core refactor](planning/refactor/README.md) is complete. For design questions apply the [E12 corrections](planning/refactor/plan.md#e12-corrections) over the remaining [E11 contract](planning/refactor/plan.md#e11-final-contract). Preserve registry leaf boundaries, automatic BatchNorm freezing and specialized gradients. Raise conflicts with settled interfaces or mathematical assumptions before changing a decision. Track the five deferred NATTEN discrepancies in [#579](https://github.com/DIAGNijmegen/lightstream/issues/579).

For authorized delegation, reviews across agents, long sessions or usage audits, open [token efficiency](.agents/skills/token-efficiency/SKILL.md) and the [maintenance guide](planning/refactor/orchestration.md). Select `gpt-6.1-terra` explicitly with no inherited conversation for implementation and routine independent reviews. Verify the actual child model before assigning work. Hold unverified or mismatched assignments. Reading [local usage metadata](planning/refactor/usage.md) is administrative only.

## Local skills

Open the relevant guides. They work as plain Markdown for other clients.

- [Analytical geometry](.agents/skills/analytical-geometry/SKILL.md) covers FX, geometry, registration and cache contracts.
- [Streaming engine](.agents/skills/streaming-engine/SKILL.md) covers installation, planning, callbacks and replay.
- [Numerical equivalence](.agents/skills/numerical-equivalence/SKILL.md) covers reference checks and diagnosis.
- [Testing](.agents/skills/testing/SKILL.md) covers test coverage and CI.
- [Documentation](.agents/skills/documentation/SKILL.md) covers MkDocs and public guidance.

- [Token efficiency](.agents/skills/token-efficiency/SKILL.md) covers delegation, model verification and handoffs.

## Execution and review

Stephan owns setup, installation, test collection and execution, compilation, builds, examples, benchmarks and runtime checks. Agents write tests and inspect source and diffs only. Keep the GPU listener offline. Never execute project code, run neural networks on CPU or trigger checks indirectly through CI. Follow the [execution policy](planning/refactor/orchestration.md#execution-policy).

Prefer FP64 CUDA for supported networks and modules. Cover multiple valid tile sizes, near-tile and irregular images, shifted seams and dimensions at least twice the tile. Use [the numerical guide](tests/README.md#fp64-verification) for bounded diagnosis. Preserve tolerances and investigate every mismatch. Stephan judges examples and numerical results.

- Keep supported APIs, specialized autograd, optimizer bindings and examples working. Preserve analytical formulas. No silent measured fallback, benchmark infrastructure or interactive playground.
- Use four spaces, descriptive names, explicit imports and NumPy-style docstrings. Explain units, ownership and non-obvious constraints.
- Include focused tests and reader-facing guidance for behavior changes. Update [manual checks](MANUAL_CHECKS.md) when selectors, prerequisites or expected results change. Track displaced checks. Never relax tolerances or remove a failing test to get a green run.
- Report changed behavior, paths, static review, proposed owner commands, expected outcomes and risks. Mark unrun checks explicitly. Pending owner verification never blocks implementation, integration or follow-up work.
