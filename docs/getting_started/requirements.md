# Requirements

For the [first prediction](quickstart.md), use Python 3.10 or later, a compatible CUDA build of PyTorch and one visible NVIDIA GPU. The base package declares `torch>=2.0.0`. Use a separate virtual environment for backends that pin a particular version.

| Task | Additional software or hardware |
| --- | --- |
| Read the API, prepare symbolic metadata or run audited data-only checks | A CPU installation of PyTorch suffices. The test selection needs the test extra. |
| Train and predict in these tutorials | CUDA, enough device memory for one tile and room for the requested outputs |
| ResNet, WSS and SSHR | A matching torchvision build |
| ConvNeXt and InceptionNeXt | timm and its compatible dependencies |
| Lightning | The `lightning` distribution, imported through `lightning.pytorch` |
| Neighborhood attention | [CUDA backend and precision requirements](../models/nat.md) |
| Large slide decoding | Optional libvips and its pyvips binding |
| Local documentation | The `docs` extra |

## Budget for the whole image

A contiguous NCHW tensor needs (N C H W) times the element size in bytes. At batch size one an 8192 × 8192 RGB image takes 192 MiB in uint8 or 768 MiB in float32. A full-resolution 16-channel float32 result alone takes 4 GiB. Gradients, the optimizer, mask, pinned copies and decoding buffers can coexist with that result.

Start with a small image and the intended precision. Choose the smallest aligned tile that both covers the model's dependencies and leaves enough useful interior. Increasing tile size usually reduces repeated computation but increases peak activation memory. If only a slide-level score is needed, a [terminal reducer](../modules/reducers.md) can avoid materializing a dense feature map.

Continue with [installation](installation.md) and [data loading](../tutorials/dataloading.md).
