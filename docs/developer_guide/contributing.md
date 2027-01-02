# Contributing to Lightstream

Start with the [architecture](../architecture/index.md) to find the code that owns the behavior. For a new operator, work through the [external registration recipe](extensions.md). Include a small example, a focused regression check and a link from the tutorial that uses the change.

## Trace a change through the engine

Follow one output back to the input tiles it needs. Each final position has one owner. During replay, several tiles can contribute to the same input gradient.

| Stage | What to preserve |
| --- | --- |
| Registration | Keep the reference target, leaf boundary, geometry and cache identity together. Selecting a specialized implementation must preserve the geometry rule. |
| FX capture | Resolve calls against the registry. Derive public output paths separately from internal reducer groups. |
| Analytical planning | Compute spatial bounds, exact sizes and replay dependencies from metadata. Verify alignment at native merges and shifted final tiles. |
| Cache validation | Trace even on a hit. A valid hit skips geometry propagation. Reuse the trace on a miss. Never probe the model with an image to infer geometry. |
| Preparation | Freeze BatchNorm before analysis. Keep optimizer bindings and restore module state on failure or disable. Cover direct, factory and distributed callers. |
| Image planning | Derive the traversal and output placement from the image dimensions and reusable geometry. |
| Forward and replay | Keep the original traversal and stable input boxes through backward. Check callback cleanup, delayed gradients and saliency capture. |

For a mixed-stride regression, trace the coarse, upsampled and pooled heads in the [original multi-output case](https://github.com/DIAGNijmegen/lightstream/blob/e17d3c7/tests/engine/test_analytical_multi_output.py). Use the coverage map below to find the corresponding assertions today.

## Preserve an existing check

Look up the original behavior in the [inventory](https://github.com/DIAGNijmegen/lightstream/blob/refactor/planning/refactor/test-inventory.md). Record the old name, new path and assertions in the [coverage map](https://github.com/DIAGNijmegen/lightstream/blob/refactor/tests/coverage-map.md) when moving a test. Keep unsupported input diagnostics and cleanup checks alongside successful paths. Follow the [testing guide](../testing.md) for markers and device selection.

For spatial changes, derive a tile's valid interval by hand. Check an input just beyond one tile, an irregular shifted edge and an image at least twice the tile size on each axis. Repeat with another valid tile width. On CUDA compare with an independent FP64 reference and verify both input and parameter gradients. Keep the native parameters, masks, mode and upstream gradients fixed across tile sizes.

## Build and preview the documentation

Use an [installed checkout](../getting_started/installation.md) at the revision you are reviewing. From the repository root run the documentation build and check its exit status before starting the preview.

```sh
python -m pip install -e ".[docs]"
python -m pip check
python -m mkdocs build --strict
python -m mkdocs serve
```

Expect a clean build with a fresh `site/index.html`. Open the local URL printed by MkDocs. Stop the preview with Ctrl+C. The [owner checklist](https://github.com/DIAGNijmegen/lightstream/blob/refactor/MANUAL_CHECKS.md#5-packaging-and-docs) uses a separate output directory for release checks.

- Add each page to `mkdocs.yml` and link to it from the relevant learning path. Use relative Markdown paths inside the site. Keep old paths working when reorganizing a guide.
- Follow the [home page](../index.md) through installation and training. Check the mobile menu, search, dark palette, image and back button.
- Navigate from [tiling](../tiling_systems.md) to the [worked CNN](../concepts/cnn_walkthrough.md). Verify the widths 30, 28 and 26 and the final origin (48, 48). Check that diagram columns stay aligned on a narrow screen. Visit the [reducer equations](../modules/reducers.md) and return through the navigation to check MathJax after page changes. Rendering the equations needs access to the configured MathJax CDN.
- Follow the [API index](../api/index.md) to a signature, its parameters and its call site. Use a definition path for each generated entry and document public aliases alongside it. Link tutorials to the same entry so fixes to a signature appear in one place.
- Open [Describe a call](../api/geometry.md#describe-a-call) and check the entries for `Operand` and `SpatialOperand`. If an entry is missing, check its definition and each package directory on its path. This site uses static discovery with `allow_inspection: false`. Give each new package an `__init__.py` file. A module docstring alone is enough.

## Check the examples

Save a complete Python block outside the checkout and run it using the installed environment, for example `python quickstart.py`. Use a fresh process for each independent example. The walkthrough's cache inspection continues the preceding block. Combine the extension guide's blocks in page order.

| Environment | Page | Expected observation |
| --- | --- | --- |
| CPU, metadata | [Registry](../api/geometry.md) | A private sine rule leaves a fresh registry empty for that function. |
| CPU, metadata | [Tile context](../api/layers.md) | The last tile begins at (48, 48) and touches the bottom and right edges. |
| CPU, data | [Image processing](../tutorials/dataloading.md) | A finite normalized batch with shape (1, 3, 67, 83). The byte counts are 16683 and 66732. |
| CUDA | [Quickstart](../getting_started/quickstart.md) and [training](../tutorials/classification.md) | One 67 × 83 prediction channel, gradient replay and one training step. |
| CUDA | [CNN walkthrough](../concepts/cnn_walkthrough.md) and [custom operator](extensions.md) | The shared input gradient is 13. The masked custom head matches the reference and restores its layer. |
| CUDA with optional packages | [ResNet](../models/resnet.md), [ConvNeXt](../models/convnext.md) and [segmentation](../tutorials/segmentation.md) | The feature grids and score maps satisfy the shape checks on each page. |

Before constructing a network, complete the [CUDA preflight](../testing.md#compare-predictions-and-gradients-on-cuda) and keep the guard in each example. Defer [neighborhood attention](../models/nat.md) until the chosen backend and hardware are available. Record the revision, environment, page, observed output and unavailable prerequisites separately for each check. Build, browser and example results for this revision await owner verification.
