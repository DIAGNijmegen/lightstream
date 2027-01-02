# Refactor decision register

The [specification](plan.md) controls technical requirements. File names and issue splits are implementation proposals. This index records why the settled choices matter.

| ID | Settled decision | Reason |
|---|---|---|
| D01 | Preserve specialized execution and move conversion into layers | Protect custom gradients and optimizer state |
| D02 | Explicit registry copies, instance decorators and family defaults | Make extensions local and deterministic |
| D03 | Stateless configurable geometry and custom sizing under one provider contract | Share mathematics and accommodate new formulas without engine branches |
| D04 | Trace with FX on every cache validation and remove real metadata probes | Check connectivity before reuse without allocating a dummy image |
| D05 | Six optional callbacks with ImageTilePlan and TileContext | Expose boundaries with little dispatch work and stable saved coordinates |
| D06 | Replace engine mixins with explicit algorithms and state owners | Make execution readable without inherited shared state |
| D07 | Preserve supported inputs and outputs | Defer independently tiled new inputs and functional rewriting |
| D08 | Rebuild tests, maintain a plain-language guide and default to CPU-safe non-model checks only | Model tests require explicit GPU selection, including reference models and NATTEN |
| D09 | Full MkDocs documentation with static figures | Teach the mathematics and API together. Defer the playground |
| D10 | Stephan owns all execution. Record [owner results](../../MANUAL_CHECKS.md#choosing-a-revision) by SHA | Catch regressions early without waiting on unrun checks. Isolate affected work when a real defect is found |
| D11 | [E11](plan.md#e11-final-contract) supersedes transitional imports and parallel geometry paths | One provider contract supports native merges, exact sizing and cache validation |
| D12 | Freeze BatchNorm statistics and affine parameters while streaming. Retain channel-only LayerNorm and LayerScale gradients | Tile-local statistics change results. Upstream gradients remain necessary |
| D13 | Stephan judges manual examples on supported devices. Require CUDA for NATTEN | Keep comparisons accessible without changing agent permissions |
| D14 | [E12](plan.md#e12-corrections) retires keep-module overrides and duplicate layer and saliency entry points | Rebuilding a leaf registration can discard its cache configuration. Keep automatic BatchNorm enforcement |
| D15 | Reserve PASS for checked numerical criteria and mark diagnostic-only output REVIEW | Finiteness alone cannot establish equivalence. Stephan judges the examples and [approved the refactor](verification.md#final-owner-decision) |

## Revisiting a decision

Record the affected ID, concrete failing example, options, tradeoff, affected issues and proposed verification. Ask Stephan to resolve consequential scope or contract changes. Once settled, record the date, rationale and superseded decision, then update the specification and affected tickets together.
