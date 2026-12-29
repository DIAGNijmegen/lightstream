# API reference

Choose the public entry point by what you have. If you're new to the package, follow [one image from native features to gradients](../architecture/index.md#trace-one-image) before selecting constructor options.

| Task | Import from | Reference |
| --- | --- | --- |
| Find the minimum tile and explain the limiting outputs | `lightstream` | [analyze_geometry](../modules/preparation.md#find-a-tile-before-preparing-the-engine) |
| Prepare a model or a zero-argument factory | `lightstream` | [prepare_streaming](../modules/preparation.md#public-api) |
| Supply existing constructor settings | `lightstream.core.constructor` | [StreamingConstructor](../modules/constructor.md) |
| Choose a supported backbone or segmentation recipe | `lightstream.models` | [Model factories](models.md) |
| Stream an image, replay gradients, inspect geometry or release a pending traversal | `lightstream.core.engine` | [StreamingEngine](../modules/scnn.md#engine-methods) |
| Reuse the same spatial weighting in PyTorch and tiled inference | `lightstream.core.reducers` | [Global reducers](../modules/reducers.md) |
| Bind a private activation, geometry provider or size formula | `lightstream.core.defaults` and `lightstream.core.registry` | [Operator contracts](geometry.md) |
| Specialize a layer or observe a tile | `lightstream.core.layers` and `lightstream.core.engine.lifecycle` | [Layer and callback contracts](layers.md) |
| Defer setup to Lightning or train a classification head | `lightstream.pl` | [Adapter](../modules/preparation.md#lightning-adapter) and [classifier](../modules/classification.md) |

## Import compatibility

The examples use the public packages. Generated entries use each symbol's definition module, which also gives an importable path for static reference tools.

| Symbol | Equivalent imports |
| --- | --- |
| `analyze_geometry` | `lightstream` and `lightstream.streaming` |
| `prepare_streaming` | `lightstream` and `lightstream.streaming` |
| `StreamingEngine` | `lightstream.core.engine` and `lightstream.core.engine.streaming_engine` |
| Historical imports | `lightstream.core.scnn` and `lightstream.core.layers.streaming*` have been removed. Use the supported packages above and `lightstream.core.layers`. |
| `LightningStreamingModule` | `lightstream`, `lightstream.pl` and `lightstream.pl.module` |
| `StreamingClassifier` | `lightstream`, `lightstream.pl` and `lightstream.pl.classification` |

The redundant attention names `NCHWNeighborhoodAttention2D` and `StreamingNeighborhoodAttention` are also removed; use `NeighborhoodAttention2D` and `StreamingNeighborhoodAttention2D`. Older pickled whole-model objects that reference removed modules may no longer load. In an environment with the old version, export a native model state dictionary, then recreate the model and load its weights before preparing it with the current API. The package resolves these names lazily. Requesting the PyTorch factory alone does not require the Lightning adapter. Named model factories resolve through the matching family package. The [checkpoint migration notes](../modules/reducers.md#migration-and-checkpoints) cover older reducer names and state.

## Where to go next

- For a model that fails FX tracing, identify the call target in the [preparation diagnostics](../modules/preparation.md#diagnose-a-preparation-error), then follow the [private registry recipe](../developer_guide/extensions.md).
- For a shape mismatch at a seam, start with the [input alignment and output stride](../modules/scnn.md#input-alignment-is-not-output-stride) and the [tile walkthrough](../concepts/cnn_walkthrough.md).
- For a delayed backward or an error in a tile callback, follow the [cleanup order](../architecture/index.md#callback-order-and-cleanup).
- For a reproducible check, follow the [device selections and FP64 comparison](../testing.md).
