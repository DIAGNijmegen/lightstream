# Operator registry and geometry

## Choose the input extent

Start with [`lightstream.analyze_geometry`](../modules/preparation.md#find-a-tile-before-preparing-the-engine) for minimum height, width and alignment. The [CNN walkthrough](../concepts/cnn_walkthrough.md#trim-the-interior) works out the borders by hand. Use [`tile_rule`](../developer_guide/extensions.md) to describe an extension's spatial requirements.

## Experimental inspection helpers

These historical analytical entry points use a different trace representation. Use the public [preparation factory](../modules/preparation.md) for a live engine. Keep a legacy inspection result separate from an installable analytical plan.

::: lightstream.core.analytical_geometry.backward.graph_cache
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.backward.minimum_square_tile
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.backward.sequential_cache
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.graph.trace_geometry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

Use a private registry when a model contains an unknown function or a module with a new spatial rule. The [external operator tutorial](../developer_guide/extensions.md) traces a composite, installs a leaf and reuses a saved size formula. The following metadata example registers a function in a local copy. It creates no model or image.

```python
import torch

from lightstream.core.defaults import production_registry
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry


rules = production_registry()
assert rules.resolve_function(torch.sin) is None
rules.register_function(torch.sin, geometry=PointwiseGeometry())
assert rules.resolve_function(torch.sin).geometry.version == 1
assert production_registry().resolve_function(torch.sin) is None
```

## Select a rule

Use a fresh production registry for an engine. The default geometry registry also supports isolated analysis. Both factories create independent tables. `OperatorRegistry.copy()` copies the mappings and retains references to their providers. A provider must never retain inputs or outputs from an analysis.

Register one target directly or decorate a provider class with a zero-argument constructor. Group registrations require an instance. A module type matches exactly unless the rule opts into subclasses. Multiple candidate bases raise a conflict. For functions the object must match exactly. For methods use the method name. An unsupported leaf requires both an explicit target and suitable geometry. An extra keep-list entry only changes tracing.

::: lightstream.core.defaults.production_registry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.defaults.default_registry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.registry.OperatorRegistry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["copy","register_module","register_modules","register_function","register_functions","register_method","register_methods","register_streaming_layer","resolve_module","resolve_function","resolve_method"]

::: lightstream.core.registry.OperatorRegistration
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["cache_identity"]

## Describe a call

The tracer preserves call order and public paths. A binding can occur repeatedly in the same argument tree. Use the context's resolver on the corresponding operand. A constant has no spatial dependency. Keep the two contributions if the same tensor occurs twice, then report the combined requirement once for that binding.

::: lightstream.core.analytical_geometry.operators.base.Operand
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.operators.base.SpatialOperand
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.operators.base.OperatorContext
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["resolve"]

## Set the spatial rules

The grid's height and width count positions. Its stride uses original input pixels. Its origin is twice the center coordinate, so an origin of one denotes a half-pixel shift. The four discarded margins are ordered top, left, bottom, right on that grid. An operator's forward rule returns a grid, immutable metadata and an input alignment pair. Its backward rule expresses the dependency in each input's units. These calculations are independent of tensor values. See [the worked intervals](../concepts/cnn_walkthrough.md#trim-the-interior).

::: lightstream.core.analytical_geometry.rules.Spatial
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.geometry.Lost
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.operators.base.ForwardGeometry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.operators.base.OperandDependency
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.operators.base.BackwardGeometry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.operators.base.GeometryOperator
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["forward","backward","output_size"]

::: lightstream.core.analytical_geometry.operators.pointwise.common.PointwiseGeometry
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

## Reuse a rule after loading

Give every provider a stable version. For external providers and opaque external modules, return a primitive configuration from `cache_fingerprint()`. Change the version if the formulas or the interpretation of saved metadata change. The engine resolves a current provider for `output_size` on every validated [plan hit](../modules/preparation.md). Enter the real image dimensions in height-width order. Size evaluation returns the internal spatial head extents, including the inputs to terminal reducers.

During preparation, `build_forward_plan` propagates tile geometry along the ordered spatial calls. The persisted plan contains size instructions. After validation, `bind_forward_plan` matches each instruction with the current call and its provider. The resulting `BoundForwardPlan` can evaluate a new image size without tracing the model again.

::: lightstream.core.analytical_geometry.forward.build_forward_plan
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.forward.bind_forward_plan
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.forward.BoundForwardPlan
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["output_sizes"]

## Report an unsupported configuration

The historical `graph.InvalidTileError` import resolves to the same exception as `errors.InvalidTileError`.

For a supported operator with insufficient interior, try a larger tile on the required lattice. For an incompatible layout, unsupported configuration or nonlocal dependency, fix the assumption identified in the diagnostic. A cache cannot make an unregistered target valid.

::: lightstream.core.analytical_geometry.errors.UnsupportedGeometryError
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.errors.InvalidTileError
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.analytical_geometry.errors.UnsupportedTileError
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []
