# Boundaries for parallel work

[E12 corrections](plan.md#e12-corrections) retire measured-era keep overrides and duplicate conversions. The registry owns leaf boundaries, streaming preparation owns BatchNorm enforcement and Stephan owns numerical verdicts. [E11](plan.md#e11-final-contract) otherwise defines the final boundaries. The T-series sequence below describes migration. C02 owns registration and identity, C05–C06 own analytical sizing and provider math, C07 owns preparation reuse and replay, and C09 removes temporary shims after C08 migrates examples.

See [specification §§2–7](plan.md) for contracts. The following map identifies the owner to consult before changing a shared boundary.

| Stage | Receives and returns | Responsible work |
|---|---|---|
| Registration | Explicit operator definitions to an isolated registry with grouped defaults | T07, T09, T24, T29 |
| FX trace | Native module plus registry to resolved calls, output paths and reducer groups | T04, T17 |
| Analysis | Resolved calls and tile dimensions to static spatial geometry with exact dependencies | T06, T08, T10–T16, T18–T19 |
| Cache | Validated model identity and serializable plan to verified geometry | T20–T23 |
| Preparation | Plan plus native modules to restored or installed model and bindings | T24–T29 |
| Image planning | Image dimensions plus geometry to image-specific traversal, sizing and output placement | T05, T18, T31 |
| Execution | Model, plan, inputs and later upstream gradients to assembled outputs and accumulated gradients | T30–T35 |

## Three integration points

- **T09 and T29.** T09 can register reference targets with reusable geometry before specialized implementations arrive. T29 binds their optional streaming implementations without duplicating target declarations. Test that selecting the specialized implementation retains the same geometry rule.
- **T19 through T23.** Build and test the pure analysis route first. Keep installation callable independently. T22 tests preparation with installation, callback binding and validated cache storage in place. T23 activates it for direct, public and distributed callers together, including examples that previously invoked legacy measurement. A valid hit still traces. It skips propagation. A miss reuses the trace. Derive public paths and internal reducer groups separately. No probing with actual tensors.
- **T32 through T35.** Retain temporary forwarding shims while both passes migrate. Keep input boxes stable across saved autograd calls. Preserve the authoritative forward traversal until replay ends. Remove mixins only after replay, saliency and distributed preparation work together.

For a concrete boundary test, follow the coarse, upsampled and pooled heads in the baseline mixed-stride case in `tests/engine/test_analytical_multi_output.py` at `e17d3c7`. Keep the equivalent case in the coverage map when its location changes.
