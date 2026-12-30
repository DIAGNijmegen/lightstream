---
name: streaming-engine
description: Use for Lightstream installation, tile planning, lifecycle, replay, reducer state or saliency changes.
---

# Lightstream streaming engine

**[E12 corrections](../../../planning/refactor/plan.md#e12-corrections).** Keep automatic BatchNorm enforcement and restoration. Migrate to from_reference/to_reference and active saliency capture without losing hooks, optimizer identity or specialized gradients. Guard disabled debug logging before constructing origin lists.

**[E11 final contract](../../../planning/refactor/plan.md#e11-final-contract).** Freeze BatchNorm statistics and affine parameters before analysis on every path. Preserve upstream gradients, guard training changes, warn once and restore flags on disable or failure. Support channel-only LayerNorm and LayerScale gradients. Retain specialized paths pending proof. Reuse unchanged preparation results and ImageTilePlan without extra traversals.

Trace the same boundary tile through both passes. See [the specification](../../../planning/refactor/plan.md) §§2 and 7.

- Inject failure after one replacement. Check original registrations, aliases, hooks, modes, dtype, device and optimizer parameter identity.
- Bind implemented callbacks once. Image events get the plan, pass events add phase and tile events share one context. A frozen wrapper does not prevent mutation of a retained Box. Save stable coordinates for autograd.
- Pair begins and ends for successful scopes, including inference and exceptions. Retain the matching traversal for delayed replay. Prevent a subsequent call from overwriting live state.
- Follow one dense head and one masked reducer. Verify public versus internal gradient order and one-shot state consumption. Count each owned output once. Sum overlapping input gradients even where adjacent tiles share low-resolution dependencies.
- Check forward and backward callers before changing a geometry helper. Start in engine/planning.py for live sizing and steps. Shape preparation uses engine/preparation.py and analytical geometry. Verify snapped final origins and actual image boundaries without probes.
