# Orchestration runbook

## Authority and state

The [handoff](publication.md) is published. Operate only with the authority granted for this session. Sol coordinates and writes to GitHub. Terra works on one assigned branch and reports to Sol. Only one coordinator should issue claims at a time.

The specification defines technical requirements. GitHub owns live claims, blockers and status. [dependencies.yaml](dependencies.yaml) and [backlog.md](backlog.md) preserve the starting graph. Follow [Start Sol](prompts/start.md) or [Resume Sol](prompts/resume.md) when invoked by the owner.

## Execution policy

Sol must relay this policy to every worker and reviewer, including existing sessions. It supersedes execution instructions in older issues, plans and skills. Continue writing tests and reviewing source, assertions, diffs and integration history. Stephan alone runs tests, collection, builds, compilation, examples, performance and runtime checks. Agents must not execute project code, even for a smoke check.

Never run neural networks on CPU, especially NATTEN. Provide GPU-only instructions for model workloads with no CPU fallback. If no safe selection exists, describe the gap instead of suggesting a broad command. Inspect CI triggers before pushing or opening or updating PRs. Avoid triggering automatic runs that conflict with this policy. Flag conflicts and continue independent work without bypassing protections.

Record the reviewed SHA, proposed owner commands, expected outcomes and risks. Use **Runtime unverified — owner-run** unless results are available for that revision. Keep a concise list of outstanding checks in #373. Never infer a pass. Review and confirmed integration unlock dependents without waiting for manual results. Known defects, required human reviews and branch protections still apply. T48 summarizes evidence and unrun checks. Stephan retains T49.

## Reconcile on every start and resume

1. Check repository identity, GitHub issue and project permissions, available workers and required CI checks. Fetch `origin/refactor` and record its current SHA. Inspect local status, branches and worktrees without overwriting edits. Report required GPU check conflicts without bypassing protections.
2. Read [#373](https://github.com/DIAGNijmegen/lightstream/issues/373) and the latest checkpoint. Inspect the entire project including closed issues, current claims, native dependencies, open and merged PRs, checks and review comments. Check for unfinished work even if no checkpoint exists.
3. Confirm reviewed changes are present in the integration branch. Investigate reversions, mismatched statuses or missing integration evidence. Resume unfinished reviews. Confirm ownership before reassigning. If GitHub is inaccessible, preserve work and report the gap before making new claims.
4. Refresh the queue below. Report the SHA, active work, discrepancies and next candidates with reasons. Continue within the session's authorization.

## Refresh the queue

Repeat after each integration, dependency change or reopening. Evaluate all open tasks, including Backlog. Exclude T49, active claims and existing PRs from new assignments. Require **every** direct blocker reviewed and integrated. Hold tasks with unresolved decisions. Check available paths and reviewers before dispatch. Prioritize P0, then work unlocking other tasks, using task ID to break otherwise equal ties.

Update the [project statuses](publication.md) and read back changes. Preserve active review and verification states. Use native blockers for real dependencies and check for cycles. A worker slot can be filled immediately when a task qualifies. See the [worked example](tutorial.md#what-comes-after-the-first-three).

At meaningful integrations and before stopping, comment on #373 with the integrated SHA, completed IDs and evidence, active workers, branches and PRs, pending decisions, next candidates and remaining risks. Include how to recover any unpushed work. Confirm the comment is visible.

## Dispatch

1. On a fresh run, start with T01 and T02, then T07 as capacity permits. Wait for T02 before T04 redirects existing callers. Use two or three workers initially. On resume use the reconciled queue.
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
- **Independent reviewer** traces high-risk math, cache and lifecycle changes against a separate expectation. Check negative cases and original test intent. For `needs:human-review`, obtain Stephan’s review or that of his designated reviewer.
- **Integrator** checks the combined diff against the current base, resolves conflicts with affected owners and confirms the reviewed diff landed on the integration branch after authorized merge. A submitted PR, merge conflict or skipped required job cannot unlock dependents.
- **Coordinator** records the integration SHA, evidence and disposition, closes the completed leaf when authorized, then refreshes native blockers. Close parents once all children are complete and the parent outcome is confirmed by review. Preserve owner control of final acceptance.

## Recovery

If a worker stops, inspect its branch, worktree and last evidence before reassignment. Preserve partial work. Confirm the former owner has stopped writing, then transfer the claim. If a new dependency appears, check for cycles and hold only affected tasks. If a prerequisite is reverted, reopen or flag it, freeze dependents and recheck integrated descendants before resuming.

Stephan owns all execution, including [manual GPU verification](manual-gpu.md). Never wait for hardware or owner results to assign, integrate, delete legacy code, or close any task, epic or milestone. Report unrun GPU tests as owner-run and unverified. If a concrete defect is reported, triage it separately. For a contract conflict submit a decision entry with a failing case. Never suppress the problem by changing expectations.

## Return format

| Field | Evidence |
|---|---|
| Assignment | Local and remote IDs, worker, reviewer, base SHA, branch and head SHA |
| Behavior | What changed and what stayed compatible |
| Verification | Owner commands, expected outcomes, unverified behavior and any supplied results |
| Handoff | Paths, inventory dispositions, docs, remaining risks and dependent tasks |
| Integration | Review decision, integrated SHA and confirmation of integrated changes |
