# GPU listener archive

**Offline.** Stephan runs checks manually using [the guide for the tested revision](../../MANUAL_CHECKS.md). Agents must leave the listener offline. Earlier handoffs and examples grant no execution access.

The [v2 runner](interactive_gpu.py) remains here because the [report tests](../../tests/equivalence/test_verification_summary.py) import its group definitions and summary logic. The [historical evidence](verification.md#evidence-by-environment) identifies earlier runs. A result applies only to its recorded revision, group, environment and selection.

The historical FP64 matrix used fixed inputs and upstream gradients. For eligible weight failures the diagnostic replay compared aligned products and accurate sums using the [existing probe](../../examples/tiling/_probes.py). A likely rounding explanation still leaves a failed assertion. See the [numerical guide](../../tests/README.md#fp64-verification) for interpretation. Keep session details and raw logs private.
