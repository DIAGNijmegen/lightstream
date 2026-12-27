# Neighborhood Attention Transformer (NAT)

Choose NAT when each query needs a bounded neighborhood. The streaming backbone returns the final normalized NCHW feature map. Place a pool and task head after that map. This optional example requires a CUDA build with FlexAttention. Run it separately from the convolution examples on hardware with enough memory for a large tile.

```python
import torch

if not torch.cuda.is_available():
    raise SystemExit("Neighborhood attention requires CUDA")

from torch.nn.attention.flex_attention import flex_attention  # Check the optional API.
from lightstream.models import streaming_nat_pico


with torch.device("cuda"):
    engine = streaming_nat_pico(
        tile_size=2560, pretrained=False, normalize_on_gpu=False,
        model_kwargs={"attention_backend": "flex", "attention_compile": "module"},
    )
engine.eval()
image = torch.randn(1, 3, 2560, 2560, device="cuda")
with torch.inference_mode():
    features = engine(image, validate_input_alignment=True)
    assert features.is_cuda and features.shape[-2:] == (80, 80)
    print(tuple(features.shape))
```

The tokenizer reduces each spatial axis by four. Three later downsampling stages halve each axis again. This gives a final grid of 80 × 80 for the 2560-pixel square. A single tile checks construction and shape. A second, larger image is required to evaluate seam parity. First-call compilation and intermediate projections need substantial GPU memory. Check [device setup](../getting_started/installation.md) before increasing the image size.

## Supported backbone

Use one RGB image per batch, evaluation mode, the default odd 7 × 7 neighborhood and dilation one. Keep dropout, attention dropout and stochastic depth at zero. The internal stages run at strides 4, 8, 16 and 32. Use a fixed NCHW layout throughout. Dilated DiNAT variants, MMDetection pipelines and detection heads are outside this guide's coverage.

## Supported dependency and API

NCHW NAT supports the PyTorch FlexAttention backend as well as NATTEN. Set
`attention_backend="auto"` (the default), `"natten"`, or `"flex"` on
`NCHWNAT`, `NCHWNATBlock`, or `NCHWNATLayer`; streaming factories accept these
through `model_kwargs`. Auto prefers a compatible NATTEN 0.17.5
constructor and otherwise selects Flex. Flex currently requires an odd square
kernel, dilation 1, and zero attention dropout. `attention_compile` accepts
`"auto"`, `"eager"`, `"kernel"`, or `"module"`; auto uses eager on CPU and
FP64 and module compilation on CUDA otherwise. The selected Flex module exposes
`effective_compile_mode` after its first call.
CUDA mask construction is compiled separately on first use, including when
attention itself is set to eager. The first call includes that setup cost.
Flex requires a PyTorch build that provides FlexAttention;
the base `torch>=2.0` dependency alone does not guarantee it. The current Docker
environment uses PyTorch 2.13.0 as the supported reference.

The supported NATTEN installation is **PyTorch 2.13.0 with the NATTEN
`v0.17.5-blackwell` build**.
That NATTEN branch identifies itself as the ordinary Python version `0.17.5`,
so a requirement such as `natten==0.17.5-blackwell` is not valid package
metadata and `natten==0.17.5` could silently select the non-Blackwell release.
The `nat` extra therefore uses the production branch's immutable source commit
`0a6a3df544fe478e97bdd77e92fd3ec14cf43cff` rather than a version specifier.

Use the repository's `nat` extra in an isolated Linux CUDA environment with Git and a matching build toolchain. This can replace the installed PyTorch and compile an extension.

```sh
python -m pip install -e ".[nat]" timm
```

To require that backend, explicitly set `attention_backend="natten"`. Keep the initial CUDA guard before importing any native backend. Its hardware smoke check is separate from the Flex example.

## NCHW NAT layers and checkpoints

`lightstream.models.nat.NCHWNATLayer` is the streaming-friendly NAT layer. It
uses NCHW tensors, channel-wise layer normalization, explicit streaming-aware
residual additions, and 1x1 convolutions for the two MLP projections. Construct
it with `channels`, `num_heads`, and the usual NAT kernel, dilation, QKV, scale,
and dropout options, or pass an existing NATTEN attention module through the
`attention` argument when converting an existing model.

`NCHWNATBlock` composes these layers into a complete stage, with per-layer
dilations and an optional NCHW downsampler. Its `blocks` and `downsample`
module names mirror the reference NHWC `NATBlock`. Use
`copy_nhwc_nat_block_to_nchw` to copy layer normalization, attention (including
relative-position bias), MLP, and optional downsampling parameters in one call.

Original NAT checkpoints retain their existing key names. `PointwiseConvMlp`
accepts the original two-dimensional `mlp.fc1.weight` and `mlp.fc2.weight`
tensors while loading and reshapes them automatically. For conversion outside
a model load, use `convert_nhwc_nat_state_dict`; use
`convert_nchw_nat_state_dict` for the inverse operation when an NHWC NAT model
is the destination. The lower-level `linear_to_pointwise_conv` and
`pointwise_conv_to_linear` helpers convert modules while preserving parameter
values, bias presence, dtype, device, training mode, and `requires_grad` flags.


## Validation

For a separate owner-run gradient comparison, start in the repository root on a compatible CUDA host. Check the requested device before running the script. Its image width must exceed the tile width. The multi-tile example requires significantly more memory than the initial single-tile inference.

```sh
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA required')" && python examples/compare_grad_natformer.py --device cuda --variant nat_pico --weights random --dtype float64 --attention-backend flex --attention-compile eager --tile-size 2560 --input-size 3072
```

Pico and nano have no pretrained checkpoints. Mini, tiny, small and base can request hosted weights. Check the input gradient and every named parameter gradient as well as the features. Eager FP64 attention can materialize dense scores and exhaust memory. Check the model's minimum tile and the backend's dtype restrictions before changing sizes. A successful construction leaves multi-tile numerical equivalence open until the comparison runs.

See [tile geometry](../tiling_systems.md) for boundary assumptions and [classifier heads](../tutorials/interfaces.md) for pooling a final feature map.

## Factory reference

::: lightstream.models.nat.factories.streaming_nat_pico

::: lightstream.models.nat.factories.streaming_nat_tiny
