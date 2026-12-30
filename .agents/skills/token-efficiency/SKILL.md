---
name: token-efficiency
description: Use for Lightstream delegation, model verification, bounded reviews, session handoffs and usage audits. For small solo fixes follow AGENTS.md directly.
---

# Efficient delegation

**[E12 corrections](../../../planning/refactor/plan.md#e12-corrections).** Use the assigned F card and changed evidence since T48. Coordinate overlapping fixtures before dispatch. F01, F03–F05 and F08 need independent final-SHA review. Sol reviews every task. No listener, polling or repeat investigations of unchanged owner failures.

**[E11 final contract](../../../planning/refactor/plan.md#e11-final-contract).** Send only the assigned C card, relevant contract lines, ownership and evidence delta. Check shared paths before dispatch. The listener is offline until fresh authorization. Avoid repeated status reads or full-suite requests.

## Model check before work

- Check available model IDs once. For implementation and routine independent review, explicitly set `model="gpt-6.1-terra"`, `fork_turns="none"` and low reasoning effort. Use medium for demanding changes. A task name sets no model. Keep Sol for coordination, final review and genuinely difficult independent reviews. Record the reason for an explicit Sol reviewer. Never silently substitute Sol for Terra.
- Launch a fresh child with a **setup-only** message. Ask it to acknowledge and wait without accessing files, tools or GitHub. Verify the child ID and actual model in runtime metadata or a first-response usage record. Record role, requested and observed model next to the claim. A name, parent model or worker self-report proves nothing.
- If missing or mismatched, hold the assignment, stop the wrong worker and report the gap. Offer a manual brief. No blind retries. Once verified, send the scoped brief to that same child. Check again on model change or resumption. Never reuse a child across unrelated tasks. Close out the work after integration and release its slot.

## Context and review

- Send the outcome, base and head, owned paths, applicable instruction paths, constraints, acceptance checks and specific uncertainties. Start with a diff summary and relevant hunks. Expand for callers, original test intent and cross-cutting risk. Read each applicable rule once per revision. Reuse unchanged evidence and revisit changed files.
- Keep the author and independent reviewer separate. Recheck affected hunks after fixes. Sol verifies findings, final head and integration without repeating the full investigation. Never drop a required review or correctness check to meet a budget.
- Start with one or two active implementers, at most three. Reserve reviewer capacity and serialize conflicting paths. Do small solo work directly when authorized. Never infer delegation authority from this skill.

## Suggested checkpoints

| Assignment | Model responses |
|---|---:|
| Routine implementation | 30–60 |
| Complex implementation | 60–120 |
| Routine review | 10–20 |
| Complex review | 20–40 |

These are reassessment points, not quotas. Aim to hand off around 60–80k worker or 80–100k coordinator input context when a natural boundary permits. Use current context, not cumulative tokens. If counters are unavailable use scope changes, long diffs or compaction as signals. At a limit, finish a nearly complete change or narrow scope and checkpoint remaining work. Avoid restarting in the middle of a coherent fix or spawning duplicate work.

Batch independent reads and authorized changes. Request compact output and allow ordinary commands enough time to finish. Prefer completion notifications or a long blocking wait over repeated short waits. No waiting on GPU jobs. At milestones record measured usage if available, otherwise mark unknown. Never poll for accounting. See the [usage guide](../../../planning/refactor/usage.md).
