# Lightstream core refactor

Stephan approved the refactor at [`9fa8e72`](https://github.com/DIAGNijmegen/lightstream/commit/9fa8e72) after reviewing the manual checks. All twelve epics are closed. The [T49 decision](https://github.com/DIAGNijmegen/lightstream/issues/432#issuecomment-8295591908) and [tracker handoff](https://github.com/DIAGNijmegen/lightstream/issues/373#issuecomment-8295592861) record the scope of acceptance.

**Five NATTEN discrepancies remain unresolved.** Stephan deferred one dilated single-layer case and four two-layer cases to [#579](https://github.com/DIAGNijmegen/lightstream/issues/579). Keep the original assertions and tolerances. See the [failure record](verification.md#open-natten-discrepancies) and [owner diagnostics](../../MANUAL_CHECKS.md#investigate-the-five-attention-parity-failures).

## Engineering record

- Read the [E12 corrections](plan.md#e12-corrections) first, then the [E11 contract](plan.md#e11-final-contract) for the remaining behavior. The [decision register](decisions.md) explains why these choices matter.
- Follow the [engine boundaries](../../docs/developer_guide/contributing.md#trace-a-change-through-the-engine) when tracing registration, cache reuse, preparation and replay.
- Use the [test inventory](test-inventory.md) for the original test definitions and baseline revision and the [coverage map](../../tests/coverage-map.md) to trace moved or replaced checks.
- Consult the [verification record](verification.md) for the T48 baseline, F08 supplement and final decision. Each result applies to its recorded revision and selection.
- For new work, start with [AGENTS.md](../../AGENTS.md), the [maintenance guide](orchestration.md) and [manual checks](../../MANUAL_CHECKS.md).

The [closed tracker](https://github.com/DIAGNijmegen/lightstream/issues/373) links the GitHub issues. The [original planning files at sign-off](https://github.com/DIAGNijmegen/lightstream/tree/9fa8e72/planning/refactor) preserve the local cards, graph, labels and dispatch instructions.
