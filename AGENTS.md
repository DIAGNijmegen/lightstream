# Working on Lightstream

For refactor work, [E12 corrections](planning/refactor/plan.md#e12-corrections) take precedence over earlier migration instructions. Keep the remaining E11 contract. Follow [E12 coordination](planning/refactor/orchestration.md#e12-coordination) and the [assigned F card](planning/refactor/issues/E12.md). Retire keep-module overrides, preserve automatic BatchNorm freezing and keep the listener offline. Stephan judges examples. F08 supplements the closed T48 before T49.

Lightstream runs PyTorch models over overlapping tiles. Each final output position has one owner. Input gradients can receive contributions from several tiles.

## Everyday work and future refactors

For any change, inspect the task, affected paths and applicable local instructions first. Read only relevant skill sections and source, then expand for dependencies or risk. Reuse unchanged context. Prefer a small direct fix to launching a team. Keep tool output short and batch independent reads. The current refactor tracker, milestone, prompts and task rules apply only to that campaign.

For authorized delegation, reviews across agents, long sessions or usage audits, open [token efficiency](.agents/skills/token-efficiency/SKILL.md). Explicitly select `gpt-6.1-terra` with no inherited conversation for implementation and routine independent reviews. Verify the actual child model before sending work. Hold unverified or mismatched assignments. Never infer the model from a name. See [local usage reporting](planning/refactor/usage.md). Reading local token metadata is an administrative action only.

## Refactor entry point

F01, F03–F05, F08, C01–C09, T19, T22, T23, T29, T35, T47 and T48 require independent agent review and Sol approval. Only Stephan may approve T49. Keep T49 and the tracker open until his explicit decision. Follow the [review policy](planning/refactor/orchestration.md#review-policy) for evidence, escalation and branch protections.

For this refactor use the runbook. Consult the [tutorial](planning/refactor/tutorial.md) when needed. On every authorized start or resume, reconcile [tracker #373](https://github.com/DIAGNijmegen/lightstream/issues/373), live dependencies, PRs and the current `refactor` revision before dispatch. The [prompts](planning/refactor/prompts/start.md) are templates. Only act on the role and permissions the user actually grants.

Read the applicable sections of the [approved specification](planning/refactor/plan.md) and [handoff](planning/refactor/README.md). Use relevant entries from the [test inventory](planning/refactor/test-inventory.md) for existing behavior. The [orchestration guide](planning/refactor/orchestration.md) explains assignment, dependencies and integration. These files alone do not authorize execution or GitHub changes.

For assigned work, read the parent and acceptance checks. Confirm prerequisites landed on the target branch. Coordinate shared paths with the orchestrator. Surface conflicts with settled interfaces, supported behavior or mathematical assumptions before changing a decision.

## Local skills

Open the relevant guides. They work as plain Markdown for other clients.

- [Analytical geometry](.agents/skills/analytical-geometry/SKILL.md) covers FX, geometry, registration and cache contracts.
- [Streaming engine](.agents/skills/streaming-engine/SKILL.md) covers installation, planning, callbacks and replay.
- [Numerical equivalence](.agents/skills/numerical-equivalence/SKILL.md) covers reference checks and diagnosis.
- [Testing](.agents/skills/testing/SKILL.md) covers migration and CI.
- [Documentation](.agents/skills/documentation/SKILL.md) covers MkDocs and public guidance.

## Review expectations

The only Lightstream execution exception is [interactive GPU verification](planning/refactor/interactive-gpu.md). After a fresh v2 handoff, Sol alone may send one relevant allowlisted group to Stephan's listener. No NATTEN, worker access, new allocations or CPU model execution. Never poll, blindly retry, or widen a selector. A v1 handoff grants no v2 access.

Prefer FP64 CUDA equivalence for every supported network and module. Cover multiple valid tiles, near-tile and irregular images, shifted seams and dimensions at least twice the tile. Use [the numerical guide](tests/README.md#fp64-verification) for bounded diagnosis. Never excuse a mismatch solely because the error is small.

During the refactor, Sol owns [MANUAL_CHECKS.md](MANUAL_CHECKS.md). Workers report changes to owner checks. Follow the [guide maintenance rule](planning/refactor/orchestration.md#keeping-manual-checks-current) before integration.

During the refactor, follow the [owner checkpoint schedule](MANUAL_CHECKS.md#when-to-check-the-refactor) and [regression procedure](planning/refactor/orchestration.md#owner-checkpoints-and-regression-handling). Keep assignments focused and request only relevant log excerpts. After dispatch, [wait for Terra’s notification](planning/refactor/orchestration.md#waiting-for-terra) when no independent work is ready. Leave environment setup, dependency installation and all execution to Stephan.

- Keep supported APIs, specialized autograd, optimizer bindings and examples working. Preserve analytical formulas. No silent measured fallback, benchmark infrastructure or interactive playground.
- Use four spaces, descriptive names, explicit imports and NumPy-style docstrings. Explain units, ownership and non-obvious constraints.
- Include focused tests and reader-facing guidance with each change. Track displaced checks. Never relax tolerances or remove a failing test to get a green run.
- Outside the Sol listener exception above, agents write tests and review source and diffs only. Stephan runs all tests, builds, compilation, examples, benchmarks and runtime checks. Do not collect tests or execute project code. Never run neural networks on CPU, especially NATTEN. Avoid indirect launches through CI. Follow the [execution policy](planning/refactor/orchestration.md#execution-policy) even when older cards or skills request runs.
- Report changed behavior, paths, static review, proposed owner commands, expected outcomes and risks. Mark unrun checks explicitly. Pending owner verification never blocks implementation, integration or follow-up work.
