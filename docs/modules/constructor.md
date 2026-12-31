# StreamingConstructor

Use `lightstream.core.constructor.StreamingConstructor` when an existing application already supplies a model, initialization callbacks and a dictionary of tile data. The [preparation factory](preparation.md) also accepts a zero-argument model factory and a managed disk path. Both public paths use the same analytical setup.

## Reuse a plan with another model

The first preparation generates a dictionary. The constructor below validates that dictionary against a separate native copy. Both graphs receive RGB values already expressed in model units. CUDA is required before either module is created.

```python
import copy

import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.constructor import StreamingConstructor


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")

with torch.device("cuda"):
    native = nn.Sequential(nn.Conv2d(3, 5, 1), nn.ReLU()).double().eval()

options = dict(
    tile_size=16, verbose=False, statistics_on_cpu=False,
    normalize_on_gpu=False, copy_to_gpu=False,
)
first = prepare_streaming(copy.deepcopy(native), **options)
cache = first.get_tile_cache()
first.disable()

constructor = StreamingConstructor(
    copy.deepcopy(native), tile_cache=cache, cache_only=True, **options
)
engine = constructor.prepare_streaming_model()
image = torch.randn(1, 3, 35, 41, device="cuda", dtype=torch.float64)
with torch.inference_mode():
    torch.testing.assert_close(engine(image), native(image), rtol=1e-9, atol=1e-11)
```

A one-pixel kernel preserves the complete 35 × 41 grid. The two paths apply the same weights. The first object contributes only the validated plan. An ordinary preparation regenerates a stale plan. `cache_only=True` rejects an incompatible plan before installation. Check the graph, registry entries, model mode and tile configuration. To regenerate, prepare a native model in ordinary mode and take a new copy with `get_tile_cache()`. An existing engine also rejects incompatible data in `load_tile_cache()` and keeps its current plan.

The constructor defaults to `verbose=True`, printing one analytical tile report after successful preparation. Set `verbose=False` to skip it. The report identifies generated or reused geometry and distinguishes forward output borders from input dependency and replay borders. See [the tile report](preparation.md#read-the-tile-report) for units and a worked rectangle.

## Choose input units and placement

- The default normalization expects RGB in the range 0–255. It divides by 255, subtracts each channel's mean and divides by its standard deviation. Set `normalize_on_gpu=False` for preprocessed floating-point inputs on the model's scale.
- Set `copy_to_gpu=True` to move the whole image to the model device before slicing. False moves one tile at a time. Both paths use the model's device for execution. The caller chooses placement before setup.
- A cold plan runs `before_streaming_init_callbacks` on the native module. Preparation restores the entry state, revalidates the graph, runs `after_streaming_init_callbacks`, then validates it again. A compatible hit skips both callback lists. Follow the [cache rules](preparation.md#constructor-settings-and-callbacks) for custom leaves and permanent changes.

Keep initialization callbacks separate from [per-tile callbacks](../architecture/index.md#callback-order-and-cleanup). If installation specializes an opaque root, the streamable root can differ from the input object. Use the returned [engine](scnn.md) to switch bindings between images.

### Migrating old setup calls

In `StreamingConstructor`, initialization callbacks and `cache_only` are keyword-only. This rejects the old positional keep-module slot; pass those settings by name.

| Previous API | Current owner |
| --- | --- |
| `add_keep_modules` or `add_modules_to_keep` | Register the boundary with `leaf=True` and its analytical geometry in a private registry. See the [extension guide](../developer_guide/extensions.md). |
| Identity conversion and restoration helpers | Use the prepared engine to restore the native model. Finish replay or call `release_slide_state()` before `disable()`. An unsupported call should fail before replacing layers. |
| `TileCacheStore.load` or `save` for the old binary format | Use `tile_cache_path` through the public factory. Keep a separate backup for older revisions. |
| A `StatisticsProbe` or an explicit measurement tolerance | Remove the observer and the `eps` preparation option. Analytical sizing does not run convolution or reducer kernels. |

For a rectangular tile or non-RGB data, direct engine callers can supply `(N, C, H, W)` with explicit normalization options. The registry and plan validator enforce the model's actual channel and alignment requirements before installation.

## Constructor reference

::: lightstream.core.constructor.StreamingConstructor
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
        show_signature_annotations: true
        members: ["__init__","prepare_streaming_model"]
