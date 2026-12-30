# Orchestration runbook

## E12 coordination

On an authorized start or resume, reconcile [E12 #545](https://github.com/DIAGNijmegen/lightstream/issues/545), [the eight F cards](issues/E12.md), tracker #373, project #79, claims, PRs and the current refactor SHA. Apply the [E12 contract](plan.md#e12-corrections) first. T48 and E11 are integrated history. Do not redispatch their work.

1. Prioritize F01. F03, F04 and F05 are independent candidates. Prefer one or two verified fresh Terra workers. Coordinate F01/F03 layer fixtures and F04/F05 engine edits. Serialize shared path changes and let Sol reconcile MANUAL_CHECKS.md and coverage-map edits.
2. F02 follows F01, then F06. F07 needs F03, F04 and F05. F08 needs F06 and F07. Check native blockers and landing evidence before dispatch. Sol reviews every final SHA. F01, F03–F05 and F08 additionally require independent review.
3. Use a single bounded brief and evidence deltas. Stay static. No listener, polling, tests, builds, example runs or CI triggers. Preserve five NATTEN findings. Missing owner runs never block implementation or integration.
4. Append F08 evidence at the integrated SHA. Keep #431 closed. Present the updated record for Stephan’s T49 decision once T48 and F08 are complete. Preserve #373 and #432 until explicit approval.

## E11 coordination

Historical context for integrated work. Follow E12 for current assignments.

Reconcile [#525](https://github.com/DIAGNijmegen/lightstream/issues/525), its [cards](issues/E11.md), the [final contract](plan.md#e11-final-contract) and current integration evidence on authorized starts or resumes. C01–C04 have no graph prerequisites. Coordinate C02/C03 preparation edits and T40/C04/C09 test ownership. Prefer one or two disjoint assignments. Never dispatch a duplicate.

C05 follows C01 and C02. C06 follows C05. C07 needs C03, C04 and C06. Then C08 restores examples and C09 completes migration. T48 requires T46, T40 and C09 directly because downstream integration does not prove T40 complete. Only Stephan can approve T49 or explicitly defer remaining owner checks.

Use the verified Terra model with a fresh context, one bounded brief and changed evidence only. Require independent final-SHA review and Sol approval for every C task. Update MANUAL_CHECKS.md with affected commands and limitations. The listener is offline. Stay static unless Stephan provides fresh v2 authorization. Never poll or retry. Stephan runs and judges examples outside pytest. Pending evidence does not block unrelated work. Retain specialized gradients if replacement evidence is missing.

## Authority and state

The [handoff](publication.md) is published. Operate only with the authority granted for this session. Sol coordinates and writes to GitHub. Terra works on one assigned branch and reports to Sol. Only one coordinator should issue claims at a time.

The specification defines technical requirements. GitHub owns live claims, blockers and status. [dependencies.yaml](dependencies.yaml) and [backlog.md](backlog.md) preserve the starting graph. Follow [Start Sol](prompts/start.md) or [Resume Sol](prompts/resume.md) when invoked by the owner.

## Review policy

F01, F03–F05, F08, C01–C09, T19, T22, T23, T29, T35, T47 and T48 require independent agent review and Sol approval. Only Stephan may approve T49. Keep T49 and the tracker open until his explicit decision. This replaces earlier human sign-off instructions for these tasks. T08 is closed and its original review is historical.

1. For `needs:agent-review`, Sol assigns a reviewer distinct from both the implementer and Sol. The reviewer checks the final diff or T48 evidence against the acceptance criteria and reports findings to Sol. Terra cannot approve its own change.
2. Resolve blocking findings and re-review affected changes after edits. Sol records the reviewer, SHA, findings, resolutions and explicit Sol decision on the PR or issue. Apply the existing targeted verification policy where relevant. Record unrun checks separately. Keep the label as a review requirement and use project status for progress.
3. Sol may integrate approved work into `refactor` under existing permissions. Agent sign-off cannot satisfy a separate GitHub protection requiring a human. Confirm integration before closing or unlocking dependents.
4. Escalate only unresolved discrepancies, architecture decisions, suspected regressions or genuine blockers. Use `needs:decision` for owner input, pause affected work and continue independent tasks. Reserve `needs:human-review` for T49 (#432). After T48 and F08 present the evidence to Stephan and await his explicit decision before closing T49, E10 or #373.

## Execution policy

**Optional exception for Sol only.** Follow [interactive GPU verification](interactive-gpu.md) after Stephan explicitly authorizes a live v2 listener. This overrides manual-only instructions solely for the fixed groups. No NATTEN, arbitrary commands, worker execution or new allocations. V1 cannot accept groups. Revert to manual mode on expiry, revocation or loss of access.

At meaningful integrations choose at most one relevant group, skip non-runtime edits and combine adjacent changes. Use the smallest selection covering the risk. Record SHA, group, counts, outcome and remaining gaps in #373. Keep host and session information private. Check summaries at natural checkpoints only. If idle, checkpoint and stop. Never wait, poll, stream logs or automatically retry. One evidence-based correction and one focused rerun on a new SHA are the limit before escalation. Do not automatically widen tolerances. Apply the [numerical interpretation rules](../../tests/README.md#fp64-verification).

Sol must relay this policy to every worker and reviewer, including existing sessions. It supersedes execution instructions in older issues, plans and skills. Continue writing tests and reviewing source, assertions, diffs and integration history. Outside the authorized listener groups, Stephan alone runs tests, collection, builds, compilation, examples, performance and runtime checks. Agents must not execute project code, even for a smoke check.

Never run neural networks on CPU, especially NATTEN. Provide GPU-only instructions for model tests with no CPU fallback. If no safe selection exists, describe the gap instead of suggesting a broad command. Inspect CI triggers before pushing or opening or updating PRs. Avoid triggering automatic runs that conflict with this policy. Flag conflicts and continue independent work without bypassing protections.

Record the reviewed SHA, proposed owner commands, expected outcomes and risks. Use **Runtime unverified — owner-run** unless results are available for that revision. Keep a concise list of outstanding checks in #373. Never infer a pass. Review and confirmed integration unlock dependents without waiting for manual results. Known defects, the review policy and branch protections still apply. T48 summarizes evidence and unrun checks. Stephan retains T49.

## Keeping manual checks current

Sol owns [MANUAL_CHECKS.md](../../MANUAL_CHECKS.md) across worktrees. On start or resume, compare changes since the last guide review recorded in #373 with the current guide. If no checkpoint exists, inspect the current selectors and changes since the last guide edit. Include T03 device selection and any PRs already in progress.

1. For every PR that adds, moves, changes or removes tests, review the impact on owner checks. Include fixtures, markers, device placement, dependencies, environment flags, CI, builds and examples. Terra supplies proposed edits or explains why existing instructions still cover the change.
2. Before merging, Sol incorporates needed edits in the same PR and resolves concurrent changes against the latest integrated guide. Keep focused commands, prerequisites, coverage, expected results and skip or failure meanings current. Group related checks and link the [test guide](../../tests/README.md) and [coverage map](../../tests/coverage-map.md) for individual cases. Keep the historical inventory intact.
3. Inspect paths, test names, selectors and device behavior in source only. Never run or collect tests. If a safe GPU-only selection is missing, remove unsafe commands and document the gap. A marker or CUDA availability alone cannot rule out CPU execution.
4. Record the changed section or a short no-change reason on the PR. After integration, confirm the guide landed with the change. Include the last reviewed SHA and any remaining gaps in the next #373 checkpoint. Link the guide instead of repeating commands in every update. Never wait for owner results or poll for completion.

## Owner checkpoints and regression handling

Use the [checkpoint table](../../MANUAL_CHECKS.md#when-to-check-the-refactor) as the schedule. On resume, catch up missed checkpoints once. At each listed integration, tell Stephan in chat and append one compact entry to #373. Include task, integrated SHA, risk, link to that revision's guide section, smallest safe command or missing selector, device and expected outcome. Combine adjacent notices when the same revision covers both. No polling, approval request or new dependency for pending results.

Record results against the actual tested SHA and case. Distinguish pending, skipped, failed and passed. Retain the last known pass for that behavior. If a safe check is missing, identify the responsible task and supply a focused test with the change when feasible. Never claim broad coverage from a smoke test.

For a reported failure, compare the affected diff against the last known good revision if available. Separate environment or selection failures from product defects. For a credible correctness defect, flag the responsible issue, identify affected descendants including already merged work and hold only work that relies on the broken behavior. Continue unrelated work. Add a regression test with the fix, review the correction independently for high-risk changes and send Stephan the smallest rerun on the fixed SHA. Resume affected work once the cause is addressed and the reviewed correction lands. Keep runtime status unverified until results arrive. Escalate unresolved correctness questions and retain Stephan's final decision.

## Efficient coordination

Apply the [efficiency skill](../../.agents/skills/token-efficiency/SKILL.md) to every delegation and long session. Use the [compact checkpoint](usage.md) in #373 at milestones and before stopping. Keep one coordinator. When approaching the context target, finish the current integration or preserve active claims and hand off. Never start overlapping coordinators.

1. Batch independent status reads and authorized updates at decision points. Read back affected records together. Preserve immediate claims, blockers, merge checks and evidence. Reuse unchanged guide sections and test dispositions.
2. Before dispatch explicitly select the model and no history fork. Send only “Acknowledge and wait. No tools, files or work until assigned.” Confirm actual model and role per the skill. For a manually launched worker require the same check. If unavailable, keep the claim pending and give Stephan the manual brief. No silent fallback.
3. Issue a [worker](prompts/worker.md) or [review](prompts/reviewer.md) brief after verification. Retire a worker after its assignment. Use available usage counters at handoff, never a polling loop. Use an explicit Sol reviewer only for a documented difficult case.

- Stephan handles dependency installation, CUDA and NATTEN setup, compilation, distributed runs, profiling, benchmarks, package and docs builds, and all test and example execution outside authorized v2 groups. Agents handle implementation, static reasoning, test design, failure analysis, Git and GitHub administration.
- Give each worker the relevant specification sections, skills and inventory entries. Expand context when an interface or risk crosses boundaries. Sol reviews routine changes. Use independent review for complex or high-risk work, including geometry, gradients, caches, lifecycle and distributed behavior. Apply the review policy above.
- Ask first for the failing case, command, SHA and relevant traceback. Link existing evidence and keep checkpoints short.

### Waiting for Terra

1. **At dispatch**, confirm the claim, base SHA, isolated worktree and owned paths once. Ask Terra to send the final commit SHA when finished and to report blockers or ownership conflicts immediately.
2. **While Terra works**, continue independent work that is ready. If the next decision depends on Terra, use the agent wait facility until a completion message, blocker or owner message arrives. Use long waits. On timeout reassess once. If no other work or new signal exists, checkpoint and stop rather than repeatedly waiting.
3. **Check only when the answer could change a decision.** If Terra reports a blocker, misses an agreed checkpoint, stops unexpectedly or another change affects the assignment, inspect only the affected state. For a missed checkpoint, ask Terra for progress first. Reuse known source and instructions. Skip routine `git status`, `git log`, fetches, worktree listings, agent checks and GitHub refreshes while waiting.
4. **At handoff**, review the combined diff at the reported SHA and arrange required independent review. Reuse that evidence through integration. Check the reviewed head, current base, protections and CI triggers before merging, then confirm the integrated SHA. Keep the required start, resume, recovery and tracker checkpoints.

## Reconcile on every start and resume

1. Check repository identity, GitHub issue and project permissions, available workers and required CI checks. Fetch `origin/refactor` and record its current SHA. Inspect local status, branches and worktrees without overwriting edits. Report required GPU check conflicts without bypassing protections.
2. Read [#373](https://github.com/DIAGNijmegen/lightstream/issues/373) and the latest checkpoint. Fetch compact project status, open claims, native blockers and PR heads in batches. Inspect changes since the checkpoint, including closed tasks, merged PRs, checks and comments affecting decisions. Expand to full reconciliation if the checkpoint is missing, inconsistent or incomplete.
3. Confirm reviewed changes are present in the integration branch. Investigate reversions, mismatched statuses or missing integration evidence. Resume unfinished reviews. Confirm ownership before reassigning. If GitHub is inaccessible, preserve work and report the gap before making new claims.
4. Refresh the queue below. Report the SHA, active work, discrepancies and next candidates with reasons. Continue within the session's authorization.

## Refresh the queue

Repeat after each integration, dependency change or reopening. Evaluate all open tasks, including Backlog. Exclude T49, active claims and existing PRs from new assignments. Require **every** direct blocker reviewed and integrated. Hold tasks with unresolved decisions. Check available paths and reviewers before dispatch. Prioritize P0, then work unlocking other tasks, using task ID to break otherwise equal ties.

Update the [project statuses](publication.md) and read back changes. Preserve active review and verification states. Use native blockers for real dependencies and check for cycles. A worker slot can be filled immediately when a task qualifies. See the [worked example](tutorial.md#what-comes-after-the-first-three).

At meaningful integrations and before stopping, comment on #373 with the integrated SHA, completed IDs and evidence, active workers, branches and PRs, pending decisions, next candidates and remaining risks. Include how to recover any unpushed work. Confirm the comment is visible.

## Dispatch

1. Use the reconciled queue and E12 coordination above. Start with one or two workers and cap concurrent implementers at three.
2. Consider open leaf tasks only. Require every direct blocker reviewed and integrated, no unresolved decision, no active claimant or conflicting PR and clear file ownership. T49 belongs to Stephan. Parent issues never enter the worker queue.
3. Check file overlap, including tests, package exports and defaults. T07 and T24 touch registry behavior. T09 and T29 own successive edits to defaults. T43 owns preparation.md and custom_models.md while T44 and T45 edit adjacent pages. T46 integrates navigation. T40 owns layer coverage and optional selectors. T47 owns replacements for any still-live measurement tests when deleting their implementation. Agree on test-file ownership before either edits. Keep the coverage map current in each change, then reconcile in T41. Serialize conflicting edits or split ownership explicitly.
4. Claim once and reread the assignment before starting. Include task ID, agent identity, integration SHA, branch, expected paths, required evidence and review owner. In offline execution use one coordinator-owned ledger with these fields and the last checkpoint. Dispatch only after recording the claim.
5. Give each worker a clean isolated worktree based on the integrated revision, for example branch `refactor-t22-fx-preparation`. The branch name avoids colliding with the existing `refactor` branch. Never share an editable checkout between workers. Keep one reviewable PR per task where practical.

## Safe changes between tasks

- Review affected assertions at each merge. T01 inventories the original revision. T02 establishes an independent reference before production callers migrate. T07 is additive and isolated.
- Migrate an obsolete assertion in the same change that removes its underlying behavior. The later suite tasks fill gaps and consolidate coverage. Do not leave tests broken until those tasks start.
- During T20–T22 keep the current route usable while exercising the replacement independently. At T23 switch every supported caller together. A model that worked before and now fails FX analysis needs a supported rule or an explicit owner decision before activation.
- Add source docstrings, tests and relevant guide updates with each change. T42–T46 assemble the full site. Document device requirements and safe owner selections.

## Worker brief

Use the [Terra template](prompts/worker.md). Record the worker identity in an issue comment when no separate GitHub account exists. Sol pushes the reviewed task branch, links the PR to its issue and targets `refactor`. Confirm the reviewed change landed before closure.

> Read AGENTS.md, the assigned task, its parent and linked specification sections. Confirm prerequisites on the supplied revision. Describe the affected contract and one independent check. Implement only assigned scope, including tests and related guidance. Preserve unrelated edits. Return the revision, changed paths, static findings, unrun checks, remaining risks and any requested decision. Do not mark the issue complete yourself.

## Review and integration

- **Worker** supplies a focused change, records test dispositions in `tests/coverage-map.md` and reports proposed owner commands and expected outcomes. Preserve the [baseline inventory](test-inventory.md). Paths in tickets name existing or proposed destinations. Add missing focused tests as part of the task.
- **Independent reviewer** traces high-risk math, cache and lifecycle changes against a separate expectation. Check negative cases and original test intent. Report findings to Sol for disposition.
- **Integrator** checks the combined diff against the current base, resolves conflicts with affected owners and confirms the reviewed diff landed on the integration branch after authorized merge. A submitted PR, merge conflict or skipped required job cannot unlock dependents.
- **Coordinator** records the integration SHA, evidence and disposition, closes the completed leaf when authorized, then refreshes native blockers. Close parents once all children are complete and the parent outcome is confirmed by review. Preserve owner control of final acceptance.

## Recovery

If a worker stops, inspect its branch, worktree and last evidence before reassignment. Preserve partial work. Confirm the former owner has stopped writing, then transfer the claim. If a new dependency appears, check for cycles and hold only affected tasks. If a prerequisite is reverted, reopen or flag it, freeze dependents and recheck integrated descendants before resuming.

Outside authorized v2 groups Stephan owns all execution, including [manual GPU verification](manual-gpu.md). Never wait for hardware or owner results to assign, integrate, delete legacy code, or close any task, epic or milestone. Report unrun GPU tests as owner-run and unverified. If a concrete defect is reported, triage it separately. For a contract conflict submit a decision entry with a failing case. Never suppress the problem by changing expectations.

## Return format

| Field | Evidence |
|---|---|
| Assignment | Local and remote IDs, worker, reviewer, base SHA, branch and head SHA |
| Behavior | What changed and what stayed compatible |
| Verification | Owner commands, expected outcomes, unverified behavior and any supplied results |
| Handoff | Paths, inventory dispositions, docs, remaining risks and dependent tasks |
| Integration | Review decision, integrated SHA and confirmation of integrated changes |
