# Lightstream refactor handoff

F01, F03–F05, F08, C01–C09, T19, T22, T23, T29, T35, T47 and T48 require independent agent review and Sol approval. Only Stephan may approve T49. Keep T49 and the tracker open until his explicit decision. See the [review policy](orchestration.md#review-policy).

**Published on GitHub.** [Tracker #373](https://github.com/DIAGNijmegen/lightstream/issues/373) · [Project #79](https://github.com/orgs/DIAGNijmegen/projects/79/views/2) · [Milestone](https://github.com/DIAGNijmegen/lightstream/milestone/1)

Use [model checks and compact handoffs](usage.md) for all delegations. Consult the [tutorial](tutorial.md) as needed. Choose [Start Sol](prompts/start.md), [Resume Sol](prompts/resume.md) or [Terra assignment](prompts/worker.md). These templates grant no authority until the owner sends instructions. The original source baseline is `e17d3c7` and the handoff was published at `461c308`. Assign work from the latest integrated `refactor` revision.

| Review | What to check |
|---|---|
| [Approved specification](plan.md) · [Test inventory](test-inventory.md) | Technical scope and all 267 starting checks |
| [Architecture](architecture.md) · [Decisions](decisions.md) | Boundaries that agents must preserve |
| [Manual checks and checkpoints](../../MANUAL_CHECKS.md#when-to-check-the-refactor) | When Stephan should check integrated changes and how to report suspected regressions |
| [Backlog by epic and wave](backlog.md) · [Tracking issue](issues/R00.md) | 12 epics, 66 tasks, 79 issues including the tracker |
| [Dependency graph](dependencies.yaml) · [Label catalog](labels.yaml) | Parentage, direct blockers, colors and initial labels |
| [Agent instructions](../../AGENTS.md) · [Orchestration](orchestration.md) | Assignment, review, evidence, escalation and restart |
| [GitHub index](publication.md) | Published issue numbers, project views and statuses |

Keep [the plan](plan.md) and [the baseline inventory](test-inventory.md) with this handoff. Track test moves and replacements in the revised test guide.

## Where to start after authorization

Start with [E12 #545](issues/E12.md), [corrections](plan.md#e12-corrections) and [coordination](orchestration.md#e12-coordination). Prioritize F01 after live reconciliation. The table shows graph roots across the campaign. T48 is closed. T49 requires T48 and F08 and remains Stephan’s decision.

| Initial candidate | Scope | Suggested order |
|---|---|---|
| [T01](issues/T01.md) | Test map and dispositions | Original phase |
| [T02](issues/T02.md) | CPU reference helper | Original phase |
| [T07](issues/T07.md) | Explicit registry | Original phase |
| [C01](issues/C01.md) | Grouped crops and native merges | E11 history |
| [C02](issues/C02.md) | Registration and identity | E11 history |
| [C03](issues/C03.md) | Fixed BatchNorm | E11 history |
| [C04](issues/C04.md) | Channel normalization and scale | E11 history |
| [F01](issues/F01.md) | Retire keep-module overrides and preserve registered cache identity | First priority |
| [F03](issues/F03.md) | Consolidate specialized layer conversion on the reference interface | Check shared paths |
| [F04](issues/F04.md) | Migrate saliency checks and remove the legacy direct hook | Check shared paths |
| [F05](issues/F05.md) | Avoid eager tile diagnostics and redundant trusted binding | Check shared paths |

Eleven tasks have no prerequisite. The remaining 55 have at least one dependency.

## Coverage of the approved plan

| Specification | Accountable tasks |
|---|---|
| §§1–3 · Scope, compatibility and ownership | T01–T06 audit and separate shared behavior. T35 and T47 check surviving imports and examples. |
| §§4–5 · Registry and analytical geometry | T07–T19 implement the contracts and mathematics. T36 tests them independently. |
| §6 · Analytical preparation and cache | T20–T23 own persistence, probe removal and distributed activation. T37 covers the public API. |
| §7 · Layers, installation and execution | T24–T35 move installation and both passes. T38–T40 verify models, reducers and layers. |
| §8 · Test overhaul | T01–T03 establish the reference and CPU policy. T36–T41 reconcile the rebuilt suite with the baseline. |
| §9 · Readability and full MkDocs site | Each change owns its docstrings and tests. T42–T46 integrate and verify the site. |
| §§10–11 · Migration and handoff | T47 removes retired paths. T48 provides baseline evidence and F08 adds the E12 supplement. T49 records the owner decision. |

## Suggested review sequence

1. Read [T29](issues/T29.md) for installation, [T22](issues/T22.md) for analytical preparation and [T23](issues/T23.md) for activating it across public and distributed callers.
2. Check [T40](issues/T40.md) and [T47](issues/T47.md). Cleanup relies on reviewed regression tests. Follow the [execution policy](orchestration.md#execution-policy). [Stephan’s optional GPU checks](manual-gpu.md) sit outside the dependency graph and never block work or closure.
3. Check [T46](issues/T46.md) for complete docs and [T49](issues/T49.md) for final owner review, independent of GPU testing.
4. Use the [PR template](../../.github/pull_request_template.md) for review evidence. The [task form](../../.github/ISSUE_TEMPLATE/refactor-task.yml) and [epic form](../../.github/ISSUE_TEMPLATE/refactor-epic.yml) on this branch cover follow-up work.

## Check the package locally

Stephan can run `python planning/refactor/validate.py` from the repository root with Python 3.10+ and PyYAML available. It reads local files only. It checks IDs, hierarchy, dependencies, labels, links, initial readiness and agreement between the manifest and issue cards. This does not run model tests.

Keep local IDs stable. GitHub owns live progress and dependencies. The local validator checks the local graph including E11 and cannot tell you what is ready today.
