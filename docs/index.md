# Lightstream

Lightstream helps you train PyTorch models when a full image and its activations exceed GPU memory. It runs the spatial part of a network on overlapping tiles. Each output position has one owner. During backward, the engine recomputes tiles and adds all contributions to the input and parameter gradients.

![A large slide passes through a CNN in overlapping tiles before prediction and gradient replay](images/ddh_08_06_2022.gif)

## Stream your first image

1. Check the [requirements](getting_started/requirements.md) and [install Lightstream](getting_started/installation.md). Check CUDA availability before constructing a network.
2. Follow the [first training step](getting_started/quickstart.md) to prepare a small CNN, compare a prediction with PyTorch and replay its gradients.
3. Choose a [Lightning classifier](tutorials/classification.md), a [dense segmentation map](tutorials/segmentation.md) or a [custom model](tutorials/custom_models.md). Check [input ranges and padding](tutorials/dataloading.md) before loading a slide.

## Choose a streaming boundary

Keep operations with known spatial dependencies inside the streamed model. A padded convolution loses context at the interior edges of a tile. The [worked CNN](concepts/cnn_walkthrough.md) shows how the engine chooses the next origin and clips a tile at a shifted seam. The [tiling guide](tiling_systems.md) derives the border and stride arithmetic.

Use fixed running statistics for BatchNorm. Training statistics computed per tile would change the prediction. For a global score, use a supported [terminal reducer](modules/reducers.md) or attach a head to the assembled features. Dense outputs still need space for the full map.

## Prepare and check a model

[Preparation](modules/preparation.md) traces the model, resolves operator rules and computes a tile plan. If a call lacks a rule, inspect the diagnostic and [register the operator](developer_guide/extensions.md) before trying again. See the [API reference](api/index.md) for public imports and the [architecture guide](architecture/index.md) for the lifetime of a plan and an image.

Use the [testing guide](testing.md) to check a shifted edge or diagnose a gradient mismatch. The [contributor guide](developer_guide/contributing.md) explains how to verify examples and build this site.

## References

<a id="1">[1]</a>
H. Pinckaers, B. van Ginneken and G. Litjens,
"Streaming convolutional neural networks for end-to-end learning with multi-megapixel images,"
in IEEE Transactions on Pattern Analysis and Machine Intelligence,
[doi: 10.1109/TPAMI.2020.3019563](https://ieeexplore.ieee.org/abstract/document/9178453)

