# Lightstream

Lightstream trains and evaluates PyTorch networks on large images. It evaluates overlapping crops, assigns each output position to one tile and replays those tiles to compute gradients. This limits the memory needed for intermediate activations. The source image and stitched outputs still require storage.

This branch is experimental. Use a checkout of this revision with Python 3.10+ and a CUDA build of PyTorch for the model examples.

```sh
python -m pip install -e .
```

- [Install and check CUDA](docs/getting_started/installation.md), then [predict and train one image](docs/getting_started/quickstart.md). The example checks the stitched result against untiled PyTorch.
- [Attach a classifier](docs/tutorials/interfaces.md), [train with Lightning](docs/tutorials/classification.md) or [combine segmentation maps with masked pooling](docs/tutorials/segmentation.md).
- [Prepare your own backbone](docs/tutorials/custom_models.md) and [reuse geometry](docs/modules/preparation.md). The public API resolves tile geometry from a symbolic graph.
- [Follow a CNN through a shifted seam](docs/concepts/cnn_walkthrough.md) or [register a local operator](docs/developer_guide/extensions.md).

Read the [documentation site](https://diagnijmegen.github.io/lightstream/) or build this checkout locally with `python -m pip install -e ".[docs]"` and `python -m mkdocs build --strict`. The [owner guide](MANUAL_CHECKS.md) lists hardware-specific checks.

## Background

H. Pinckaers, B. van Ginneken and G. Litjens, [Streaming convolutional neural networks for end-to-end learning with multi-megapixel images](https://ieeexplore.ieee.org/abstract/document/9178453), IEEE Transactions on Pattern Analysis and Machine Intelligence, DOI 10.1109/TPAMI.2020.3019563.
