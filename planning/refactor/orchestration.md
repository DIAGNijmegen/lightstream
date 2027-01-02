# Maintenance and review

Start with [AGENTS.md](../../AGENTS.md). Use the issue or request for the current change. The [completed refactor](README.md) records the design and historical evidence. Check the relevant [specification](plan.md), [decision](decisions.md) and [original test](test-inventory.md) when compatibility is at risk.

## Scope and handoff

For a small fix, inspect the affected paths and work directly. When resuming shared work, confirm the target revision, working changes, active owners, open PRs and direct dependencies. Preserve partial edits. Resolve ownership conflicts before assigning a path. Confirm the previous worker stopped before transferring work.

When Stephan authorizes delegation, use the [model check](../../.agents/skills/token-efficiency/SKILL.md#model-check-before-work) before releasing the brief. Give each verified worker an isolated worktree. Relay the [execution policy](#execution-policy) to every worker and reviewer. Include the following details in the assignment.

- **Implementation** — outcome, base SHA, branch, owned paths, applicable rules, constraints and acceptance checks. Ask for the final SHA, changed behavior, focused tests, guide impact, risks and blockers.
- **Independent review** — base and final head, criteria, affected paths, known risks and previous findings. Request a static verdict on the exact SHA with file and line evidence. Reviewers report findings without editing or integrating.
- **Resumption** — verify the [handoff](usage.md#compact-checkpoint) against Git and the active issue or PR. Continue independent work while workers are busy. Otherwise wait for completion or a blocker. Avoid repeated status reads.

## Review policy

Sol checks the final diff, scope and integration evidence. Use an independent reviewer for high-risk changes involving geometry, gradients, cache identity, lifecycle or distributed behavior. Honor any additional requirements on the active issue. For `needs:agent-review`, use a reviewer distinct from the implementer and Sol. Resolve blocking findings, then recheck affected changes at the final SHA. Record the reviewer, SHA, findings, resolutions, Sol decision and verification gaps on the authorized PR or issue.

Check target branch, head, protections and CI triggers before any authorized integration. Confirm the reviewed change landed before closing work or releasing dependents. Preserve required human reviews. Surface architectural conflicts, regressions and unresolved correctness questions to Stephan. Continue independent work.

## Execution policy

Stephan alone sets up environments and runs collection, tests, compilation, examples, builds, distributed checks, profiling and benchmarks. Keep the [GPU listener](interactive-gpu.md) offline. Agents may write tests and inspect source, diffs and history. Never execute project code or trigger execution indirectly through CI. Check workflow triggers before pushing or changing PRs.

Give Stephan the smallest relevant selector, device requirements, expected outcome and risks. Neural networks require explicit CUDA placement, including reference models and NATTEN. Report a coverage gap if a safe selection is unavailable. Mark unrun checks as **runtime unverified, owner-run**. Pending runs do not block integration or follow-up work.

## Keeping manual checks current

Review [MANUAL_CHECKS.md](../../MANUAL_CHECKS.md) with changes to tests, fixtures, markers, device placement, dependencies, examples or builds. Workers report affected sections. Sol reconciles shared edits before integration. Inspect selectors and device behavior statically. Include prerequisites, expected outcomes and skip meanings. Link the [test guide](../../tests/README.md) and [coverage map](../../tests/coverage-map.md) for individual cases. Keep the baseline inventory intact.

## Owner checkpoints and regression handling

For affected behavior use the [owner guide](../../MANUAL_CHECKS.md#choosing-a-revision). Record the tested SHA, selection, counts and environment with the relevant change. Distinguish skipped, pending, failed and passed cases. Preserve the last known pass for that behavior.

Compare a reported failure with the last passing revision. Check the environment and selection before diagnosing a product defect. Identify affected callers and already integrated dependents. Hold only work that relies on the broken behavior. Include a focused regression check, obtain independent review for high-risk corrections and give Stephan the smallest rerun on the fixed revision. Keep failures open until evidence resolves them. Preserve the original tolerances.
