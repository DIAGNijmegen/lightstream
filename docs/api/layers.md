# Specialized layers and tile callbacks

For a supported convolution, prepare the native model and use the [engine's installed module](../modules/scnn.md). Layer authors can follow the [CUDA extension example](../developer_guide/extensions.md) for a complete installation and native gradient check. The metadata example below examines a shifted edge without constructing a model.

```python
from lightstream.core.engine.lifecycle import TileContext
from lightstream.core.engine.planning import ImageTilePlan
from lightstream.core.geometry import Box, Sides


plan = ImageTilePlan(80, 80, 32, 32, 26, 26, 3, 3, (1, 1))
y, x, sides = list(plan)[-1]
assert (y, x) == (48, 48)
assert sides == Sides(False, False, True, True)
location = Box(y, 32, x, 32, sides)
context = TileContext(plan, "backward", 8, location)
location.y = 0
assert context.input_box.y == 48
```

The [worked example](../concepts/cnn_walkthrough.md#shift-the-last-tile) explains why the last start moves. Input box lengths and origins use image pixels. At index eight the ninth tile touches the bottom and right boundaries. The callback keeps its coordinates when a mutable caller cursor moves.

## Convert a layer

Use a private [registry](geometry.md) to pair a native module with a specialized class. Its `reference_type` names the native class. The installation transaction supplies live geometry to the class method. Restore the original object with all registrations, mode, parameter and buffer identities. This includes shared paths and removable hook handles. Installation can undo registration changes. A conversion that modifies a caller's tensor contents or an external optimizer has effects beyond that transaction.

::: lightstream.core.layers.base.StreamingLayer
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["from_reference","to_reference"]

## Bind a traversal

These types describe callback data. A plan belongs to one image. Its alignment and nominal step are height-width pairs in input pixels. Its iterator yields the final starts in row-major order. A context belongs to a single tile invocation. Its phase is `forward` or `backward` and its index starts at zero.

::: lightstream.core.engine.planning.ImageTilePlan
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.engine.lifecycle.TileContext
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.engine.lifecycle.FrozenBox
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.geometry.Sides
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

### Scope boundaries

| Optional methods | Shared argument(s) | Typical use |
| --- | --- | --- |
| `begin_image`, `end_image` | `plan` | Retain or discard one image-wide buffer. |
| `begin_pass`, `end_pass` | `plan, phase` | Reset visited positions separately for evaluation and replay. |
| `begin_tile`, `end_tile` | `context` | Remember the tile's input coordinates through its own autograd call. |

A layer can provide any subset. Avoid defining placeholders for scopes it ignores. [Cleanup order](../architecture/index.md#callback-order-and-cleanup) matters if the next layer raises while entering or leaving the same scope.

## Built-in layers

`StatisticsProbe` is a compatibility identity for the measured route. The following names come from `lightstream.core.layers`. Keep your native module until preparation chooses a replacement. `ChannelLayerNorm` reduces channels per position. [LayerScale](../modules/scnn.md#layerscale-for-discoverable-learned-scaling) broadcasts a learned multiplier. `StreamingMerge` supports the modes `add` and `multiply`. Neighborhood attention accepts NCHW features and wraps a backend with NHWC inputs. Its compatibility names `NCHWNeighborhoodAttention2D` and `StreamingNeighborhoodAttention` refer to `NeighborhoodAttention2D` and `StreamingNeighborhoodAttention2D`, respectively.

::: lightstream.core.layers.statisticsprobe.StatisticsProbe
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.conv.StreamingConv2d
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.layer_norm.ChannelLayerNorm
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.layer_norm.StreamingChannelLayerNorm
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.layer_scale.LayerScale
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.layer_scale.StreamingLayerScale
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.merge.StreamingMerge
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.attention.neighborhood.NeighborhoodAttention2D
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.attention.neighborhood.StreamingNeighborhoodAttention2D
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []

::: lightstream.core.layers.upsample.StreamingUpsample2d
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: []
