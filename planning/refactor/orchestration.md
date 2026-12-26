# Orchestration runbook

## Authority and state

The handoff is in local review. There is no assignment or permission to publish, push, merge or implement solely from this document. When authorized, establish the integration revision containing the approved handoff before workers start. A fresh clone must include the specification, inventory, skills and issue definitions.

Before publication use [dependencies.yaml](dependencies.yaml) for planned relationships. After publication GitHub owns live assignment, blockers and status. Retain the manifest as a snapshot and a local-to-remote ID mapping. Read the actual integration revision and live issue before dispatch. A stale local wave is insufficient.

## Dispatch

1. One coordinator controls claims for the target branch. Start with T01 and T02, then T07 as capacity permits. Wait for T02 before T04 redirects existing callers. Use two or three workers initially. Prefer tasks unlocking dependent work when risk and resource needs are comparable.
2. Consider open leaf tasks only. Require every direct blocker integrated and verified, no unresolved decision, no active claimant or conflicting PR and a CPU environment appropriate for the task. T49 belongs to Stephan. Parent issues never enter the worker queue.
3. Check file overlap, including tests, package exports and defaults. T07 and T24 touch registry behavior. T09 and T29 own successive edits to defaults. T43 owns preparation.md and custom_models.md while T44 and T45 edit adjacent pages. T46 integrates navigation. T40 owns CPU layer coverage and optional selectors. T47 owns replacements for any still-live measurement tests when deleting their implementation. Agree on test-file ownership before either edits. Keep the coverage map current in each change, then reconcile in T41. Serialize conflicting edits or split ownership explicitly.
4. Claim once and reread the assignment before starting. Include task ID, agent identity, integration SHA, branch, expected paths, required evidence and review owner. In offline execution use one coordinator-owned ledger with these fields and the last checkpoint. Dispatch only after recording the claim.
5. Give each worker a clean isolated worktree based on the integrated revision, for example branch `refactor-t22-fx-preparation`. The branch name avoids colliding with the existing `refactor` branch. Never share an editable checkout between workers. Keep one reviewable PR per task where practical.

## Safe changes between tasks

- Keep affected checks passing at each merge. T01 inventories the original revision. T02 establishes an independent reference before production callers migrate. T07 is additive and isolated.
- Migrate an obsolete assertion in the same change that removes its underlying behavior. The later suite tasks fill gaps and consolidate coverage. Do not leave tests broken until those tasks start.
- During T20–T22 keep the current route usable while exercising the replacement independently. At T23 switch every supported caller together. A model that worked before and now fails FX analysis needs a supported rule or an explicit owner decision before activation.
- Add source docstrings, tests and relevant guide updates with each change. T42–T46 assemble the full site. Keep the newly introduced CPU checks and examples runnable with the declared dependencies.

## Worker brief

> Read AGENTS.md, the assigned task, its parent and linked specification sections. Confirm prerequisites on the supplied revision. Describe the affected contract and one independent check. Implement only assigned scope, including tests and related guidance. Preserve unrelated edits. Return the revision, changed paths, results, skips, remaining risks and any requested decision. Do not mark the issue complete yourself.

## Review and integration

- **Worker** supplies a focused change, updates affected inventory entries and reports exact commands and outcomes. Paths in tickets name existing or proposed destinations. Add missing focused tests as part of the task. Until T03, use explicit CPU fixtures and check actual collection.
- **Independent reviewer** traces high-risk math, cache and lifecycle changes against a separate expectation. Check negative cases and original test intent. For `needs:human-review`, obtain Stephan’s review or that of his designated reviewer.
- **Integrator** checks the combined diff against the current base, resolves conflicts with affected owners and reruns the relevant selections. Merge only with authorization. Verify on the integration branch. A submitted PR, merge conflict or skipped required job cannot unlock dependents.
- **Coordinator** records the integration SHA, evidence and disposition, closes the completed leaf when authorized, then refreshes native blockers. Close parents only after all children and the parent outcome are verified. Preserve owner control of final acceptance.

## Recovery

If a worker stops, inspect its branch, worktree and last evidence before reassignment. Preserve partial work. Confirm the former owner has stopped writing, then transfer the claim. If a new dependency appears, check for cycles and hold only affected tasks. If a prerequisite is reverted, reopen or flag it, freeze dependents and recheck integrated descendants before resuming.

Stephan owns [manual GPU verification](manual-gpu.md). Never wait for hardware or owner GPU results to assign, integrate, delete legacy code, or close any task, epic or milestone. Report unrun GPU tests as owner-run and unverified. If a concrete defect is reported, triage it separately. For a contract conflict submit a decision entry with a failing case. Never suppress the problem by changing expectations.

## Return format

| Field | Evidence |
|---|---|
| Assignment | Local and remote IDs, worker, reviewer, base SHA, branch and head SHA |
| Behavior | What changed and what stayed compatible |
| Verification | Commands, environment, counts, failures, skips and untested behavior |
| Handoff | Paths, inventory dispositions, docs, remaining risks and dependent tasks |
| Integration | Review decision, integrated SHA and post-integration results |
