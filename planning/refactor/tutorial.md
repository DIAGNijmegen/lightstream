# Running the Lightstream refactor with Sol and Terra

Start in a checkout of [refactor](https://github.com/DIAGNijmegen/lightstream/tree/refactor). Sol coordinates the work and maintains GitHub. Each Terra worker owns one task in a separate worktree. Stephan decides changes to the approved architecture and owns final acceptance.

## Delegation and costs

Follow the [efficiency skill](../../.agents/skills/token-efficiency/SKILL.md) and [usage guide](usage.md). Before any manual or automatic assignment, verify the observed child model after an acknowledgement only. Give a verified worker one issue. For independent review use the [review brief](prompts/reviewer.md). On a coordinator change, transfer one compact checkpoint and stop the old coordinator before resuming.

## Choose a session

| Situation | What to do |
|---|---|
| Start implementation for the first time | Open Sol at the repository root and paste the block in [Start Sol](prompts/start.md). |
| Continue after any interruption or context reset | Open Sol on the same repository and paste [Resume Sol](prompts/resume.md). Confirm the previous coordinator has stopped before transferring control. |
| Launch a worker manually | Ask Sol for the completed [Terra brief](prompts/worker.md). Open Terra in the worktree Sol assigned and send only an acknowledgement request first. Confirm the observed model before pasting the filled brief. Return its report to Sol. |
| Inspect progress only | Ask Sol to read the tracker, current branch and open PRs and report the next eligible tasks without writing, claiming or dispatching anything. |

The start and resume prompts authorize implementation, GitHub updates and reviewed merges into `refactor` **when you send them**. Reading these files or opening the repository does not launch agents. There is no background scheduler. A new chat needs the resume instruction and access to the repository and private project.

## First session

1. Give Sol the start prompt. Check its first report for the current branch SHA, GitHub access, active claims, automatic CI triggers and available delegation tools.
2. Sol checks the [Ready view](https://github.com/orgs/DIAGNijmegen/projects/79/views/3) against the full project and actual integration evidence. Use [E12 coordination](orchestration.md#e12-coordination) for #545–553. Prioritize F01. Check live prerequisites, claims and shared files before adding any other assignment. T49 waits for both the closed T48 and the new F08 evidence.
3. Sol creates separate worktrees and supplies the task, acceptance criteria, reviewer, test expectations and relevant skills to each worker. If Sol cannot select Terra, use the manual workflow above. Avoid opening two workers in the same checkout.
4. Terra returns a commit, static findings and proposed owner checks. Sol reviews the diff, arranges independent review where required, opens or updates the PR against `refactor`, confirms the reviewed diff landed and records the SHA and pending owner checks.
5. Inspect the first PRs for readable code, meaningful tests and understandable docs. Ask Sol to keep concurrency low if the review queue grows.

## What comes after the first three?

The T-series example below illustrates the original rollout. A task becomes a candidate once **all** its direct prerequisites have been reviewed and integrated. Sol also checks claims, decisions, shared paths and reviewer capacity. Issue numbers and epic order do not determine scheduling.

| Integrated work | Newly eligible work, assuming the original graph |
|---|---|
| T01, test inventory | [T03 #387](https://github.com/DIAGNijmegen/lightstream/issues/387), separate CPU and GPU test selection |
| T02, CPU reference | [T04 #388](https://github.com/DIAGNijmegen/lightstream/issues/388), unify output helpers |
| T07, registry, alone | No immediate successor. T17 also needs T08 and T24 also needs T06. |
| T04 | [T05 #389](https://github.com/DIAGNijmegen/lightstream/issues/389), live tile planning, and [T06 #390](https://github.com/DIAGNijmegen/lightstream/issues/390), model geometry |
| T05 | T31, output assembly. T30 also needs T24. |
| T06 | T08, geometry contexts. T24 is eligible too if T07 has landed. |

If only T01, T02 and T07 are complete, expect **T03 and T04**. They can run concurrently if their edits are compatible. Sol need not wait for all three initial tasks. The [backlog](backlog.md#earliest-possible-waves) shows the whole original sequence and the [issue index](publication.md) links to the live tickets.

## Using the plan and skills

Read [AGENTS.md](../../AGENTS.md) for shared rules. The [specification](plan.md) defines the design. The [decision log](decisions.md) explains settled choices. The [inventory](test-inventory.md) preserves the original 267 test definitions. There is no need to run a planning skill again to begin a ticket.

Sol includes the matching guides in each assignment. If a client supports skill names, ask it to use `$analytical-geometry` and `$testing` for T07, for example. Otherwise tell it to read the linked Markdown files directly.

| Skill | Use for |
|---|---|
| [Analytical geometry](../../.agents/skills/analytical-geometry/SKILL.md) | FX, registry, geometry and analytical caches |
| [Streaming engine](../../.agents/skills/streaming-engine/SKILL.md) | Installation, tile planning, callbacks and replay |
| [Numerical equivalence](../../.agents/skills/numerical-equivalence/SKILL.md) | Independent forward and gradient comparisons |
| [Testing](../../.agents/skills/testing/SKILL.md) | Coverage migration, CPU selection and CI |
| [Documentation](../../.agents/skills/documentation/SKILL.md) | MkDocs, explanations and examples |

## Monitoring and restarting

Use the [board](https://github.com/orgs/DIAGNijmegen/projects/79/views/2) for progress and [Human review](https://github.com/orgs/DIAGNijmegen/projects/79/views/6) for T49 only. Track [agent review tasks](https://github.com/DIAGNijmegen/lightstream/issues?q=is%3Aopen+label%3Aneeds%3Aagent-review) by status. Sol records independent review and approval on the PR or issue. Check `needs:decision` for escalations. Sol writes to GitHub and checks each update. Terra reports to Sol. Project views reflect recorded status and can lag behind merges. The [runbook](orchestration.md) explains reconciliation.

Before ending a session, ask Sol to checkpoint [#373](https://github.com/DIAGNijmegen/lightstream/issues/373). On restart, expect Sol to report the integrated SHA, unfinished PRs, active owners, discrepancies and proposed next tasks before dispatch. If the last session stopped abruptly, Sol reconstructs progress from GitHub and available worktrees. Unpushed edits on another machine need recovery there.

Stephan owns T49 and execution outside the authorized v2 groups. Agents write tests and review code statically. Never run neural networks on CPU, especially NATTEN. Pending owner checks never block progress. Follow the [execution policy](orchestration.md#execution-policy), including checking automatic PR workflows. In an active session, send Sol this policy directly and ask it to relay it to all workers.
