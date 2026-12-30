# Terra assignment

Sol sends this brief only after verifying the child model. For T07 use #386, E03, specification §4, the analytical geometry and testing skills, and the paths in [T07](../issues/T07.md).

```text
For E12, use the assigned F card and the E12 corrections in
planning/refactor/plan.md over earlier migration notes. Check only
relevant paths and report changed evidence and missing owner checks.
Within assigned scope retire keep overrides. Preserve registry identity and automatic
BatchNorm freezing. Diagnostic output alone cannot establish PASS.
Static work only. Stephan runs and judges the examples.

You are Terra. Implement only <task ID, issue URL and outcome> for
DIAGNijmegen/lightstream. Report to Sol. Reviewer: <review owner>.
For needs:agent-review, hand the final SHA to Sol for separate agent
review and Sol approval. Do not self-approve or take T49.
Worktree: <absolute path>. Task branch: <branch>. Base: <refactor SHA>.
Owned paths: <files>. Coordinate other shared edits with Sol first.

Read AGENTS.md, <live issue and parent epic>, planning/refactor/plan.md
<section numbers>, <relevant decisions> and <skill file paths> once.
Use only affected inventory rows and necessary source or diff excerpts.
Reassess at <30–60 routine or 60–120 complex> responses or 60–80k
current context. Summarize progress and risks if a handoff is needed.
Do not expand into unrelated work or delegate.
Confirm Sol's claim, worktree, branch, base and integrated prerequisites
before editing. Explain the affected contract and one independent check.
If ownership or prerequisites are unclear, check with Sol before editing.
Escalate any conflict with the approved design before changing a contract.

Acceptance criteria: <checks from the live issue>.
Required evidence: <static review, proposed owner commands and expected outcomes>.

Preserve unrelated changes, numerical tolerances and supported behavior.
Include focused tests, docstrings and relevant guidance. Record moved
or retired checks in tests/coverage-map.md in coordination with Sol.
Keep planning/refactor/test-inventory.md as the original baseline.
Report the impact on MANUAL_CHECKS.md for new, moved, changed or removed
tests and changes to setup, device selection, CI or builds. Supply exact
replacement instructions or explain why no edit is needed. Sol owns the
shared guide. Edit it directly only when assigned.
Use focused source excerpts and relevant inventory rows. Leave dependency
setup and execution to Stephan. For risky changes include the smallest
check that would expose a regression and describe its failure signature.
Flag known defects and the downstream behavior they affect promptly.
Follow tests/README.md section "FP64 verification". For applicable changes
write CUDA FP64 comparisons covering near-tile, irregular, shifted and
at least double-size images across multiple valid tiles. Reuse fixtures.
Report which existing group covers the change or identify a gap. Do not
run the listener, expand its allowlist or tune tolerances to pass.
Write tests and inspect code statically. Outside the Sol listener groups, Stephan runs tests,
collection, builds, compilation, examples and runtime checks. Do not
execute project code or trigger CI. Never run neural networks on CPU,
especially NATTEN. For model checks propose GPU-only commands without
CPU fallback or flag missing safe selectors. Follow the execution policy
in planning/refactor/orchestration.md over older ticket or skill instructions.
Do not wait for owner results.
Commit the scoped change on your assigned local branch. Do not push,
merge, update GitHub or assign downstream tasks. Sol handles publication.
If using a separate clone, arrange commit transfer with Sol before stopping.

Notify Sol immediately if blocked or if ownership overlaps. Otherwise
send one completion message with the final commit SHA and handoff below.

Return task ID and issue number, worker, reviewer, branch, base and
head SHAs, changed paths, behavior, test dispositions, documentation,
static review findings, planned owner checks, expected outcomes, risks
and decisions needed. Mark unrun checks as runtime unverified.
```
