# Neighborhood Attention Transformer (NAT)

Named factories such as `streaming_nat_tiny` return a prepared NCHW feature
extractor. They preserve neighborhood attention during measurement, require
zero stochastic rates, and accept supplied `tile_cache` geometry. For Lightning,
pass the factory with its arguments bound as `engine_factory`; only rank zero
measures geometry.

## Initial streaming target

The initial Lightstream target is the **standalone NAT backbone** with this
deliberately narrow contract:

- batch size **1**;
- an odd neighborhood-attention kernel, initially **kernel size 7**;
- dilation fixed to **1**;
- evaluation mode;
- dropout, attention dropout, and stochastic depth disabled; and
- four backbone feature maps in **NCHW** layout.

Equivalence work must cover the forward result, the input gradient, and every
parameter gradient between conventional and streaming execution.

The initial target explicitly excludes **DiNAT**, **DiNAT-s**, MMDetection,
detection heads, training-mode dropout, and stochastic depth. These exclusions
are not claims that those configurations can never be supported; they are
outside the first validation boundary.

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
Auto fallback to Flex requires a PyTorch build that provides FlexAttention;
the base `torch>=2.0` dependency alone does not guarantee it. The current Docker
environment uses PyTorch 2.13.0 as the supported reference.

For example, select Flex through a streaming factory:

```python
from lightstream.models.nat import streaming_nat_pico

model = streaming_nat_pico(
    tile_size=2560,
    model_kwargs={"attention_backend": "flex", "attention_compile": "module"},
)
```

The supported NATTEN installation is **PyTorch 2.13.0 with the NATTEN
`v0.17.5-blackwell` build**.
That NATTEN branch identifies itself as the ordinary Python version `0.17.5`,
so a requirement such as `natten==0.17.5-blackwell` is not valid package
metadata and `natten==0.17.5` could silently select the non-Blackwell release.
The `nat` extra therefore uses the production branch's immutable source commit
`0a6a3df544fe478e97bdd77e92fd3ec14cf43cff` rather than a version specifier.

Install the supported combination (and build NATTEN for the CUDA architecture
visible on the build host) with:

```console
pip install 'lightstream[nat]'
```

For a controlled Blackwell build where CUDA is not visible during installation,
install PyTorch first and force the desired architecture while installing the
same immutable source revision:

```console
pip install 'torch==2.13.0'
NATTEN_WITH_CUDA=1 NATTEN_CUDA_ARCH=10.0 pip install \
  'natten @ git+https://github.com/SHI-Labs/NATTEN.git@0a6a3df544fe478e97bdd77e92fd3ec14cf43cff'
pip install --no-deps lightstream
```

Change `NATTEN_CUDA_ARCH` only when the production GPU has a different compute
capability. NATTEN is optional, so installing Lightstream without the `nat`
extra continues to support models that do not use neighborhood attention.
The NHWC reference model checks for package version `0.17.5`, and its NAT layer
uses the `NeighborhoodAttention2D` constructor with `rel_pos_bias=True`
explicitly. The immutable dependency pin is what distinguishes
the supported Blackwell source from other builds that report the same version.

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

Run the comparison example in the target environment, choosing tile and input
sizes that fit the available memory and geometry:

```console
python examples/compare_grad_natformer.py --variant nat_pico --weights random --dtype float32 --attention-backend flex --attention-compile module --tile-size 2560 --input-size 3072
python examples/compare_grad_natformer.py --variant nat_pico --weights random --dtype float64 --attention-backend flex --attention-compile eager --tile-size 2560 --input-size 3072
python examples/compare_grad_natformer.py --variant nat_pico --weights random --dtype float64 --attention-backend natten --tile-size 2560 --input-size 3072
```

Pico and nano have no pretrained checkpoints; they retain mini's depths and
receptive field. FP64 eager Flex can materialize dense scores and exhaust GPU
memory, and the example sizes are not guaranteed to fit. These commands have
not yet been run for this implementation, so streaming equivalence is not yet
established.
