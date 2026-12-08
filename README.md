# Lightstream

**Warning: This branch offers no formal support and should be regarded as experimental**

Lightstream is a Pytorch library to train CNN's with large input images. Parsing large inputs is achieved through a combination of 
gradient checkpointing and tiling the input image. For a full overview of the streaming algorithm, please read the article:

[1] H. Pinckaers, B. van Ginneken and G. Litjens, "Streaming convolutional neural networks for end-to-end learning with multi-megapixel images," in IEEE Transactions on Pattern Analysis and Machine Intelligence, [doi: 10.1109/TPAMI.2020.3019563](https://ieeexplore.ieee.org/abstract/document/9178453)


![](docs/images/ddh_08_06_2022.gif)

## Installation
The lightstream repository can be installed using pip, or you can alternatively clone the git repository and build the wheel.

```python
pip install lightstream
```

We also recommend to install the albumentationsxl package, which is an albumentations fork with a pyvips backend to preprocess large images

```python
pip install albumentationsxl
```


### Requirements
The lightstream package requires PyTorch version 2.0 or greater. PyTorch Lightning is optional for the PyTorch API and required for the Lightning adapter.
- PyTorch 2.0.0 or greater
- PyTorch Lightning 2.0.0 or greater (Lightning integration)
- Albumentationsxl (recommended)
Furthermore, we recommend a GPU with at least 10 GB of VRAM, and a system with at least 32 GB of RAM.


## Using lightstream with pre-trained networks
Lightstream provides named streaming feature extractors for ResNet, ConvNeXt,
InceptionNeXt and NAT, along with custom architectures. Optional model backends
are imported only when requested.

```python
from torchvision.models import ResNet18_Weights
from lightstream.models import streaming_resnet18

model = streaming_resnet18(
    tile_size=2880,
    weights=ResNet18_Weights.DEFAULT,
    tile_cache_path="resnet18.geometry",
)
# features = model(image)
```

For Lightning, pass `partial(streaming_resnet18, ...)` as `engine_factory` to
`StreamingClassifier`. Preparation runs in `setup()`, with geometry measured
only on global rank zero. For custom backbones, use `prepare_streaming()`.

## Documentation
For a plain PyTorch loop, Lightning classification, and distributed preparation,
see the [PyTorch and Lightning interface guide](docs/tutorials/interfaces.md).

The documentation can be found at https://diagnijmegen.github.io/lightstream/

Alternatively the documentation can be generated locally using 

```
make docs
```
##
