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

## Selecting the NATTEN GEMM route

NATTEN exposes the GEMM route as a process-wide backend setting. Select it
explicitly after the CUDA guard and before constructing or running the model:

```python
import torch

if not torch.cuda.is_available():
    raise SystemExit("NATTEN requires CUDA")

import natten

natten.use_gemm_na(False)  # Use True to enable the GEMM route.
print("NATTEN GEMM enabled:", natten.is_gemm_na_enabled())
```

Keep the chosen setting consistent for the untiled reference, streaming
forward and backward, and any delayed replay. The setting is shared by other
NATTEN work in the process; coordinate changes with that work. Lightstream
does not select or restore this process-wide route. The route flag is separate
from both NATTEN's `use_tf32_in_gemm_na` and PyTorch's FP32 precision policy.
Selecting `attention_backend="natten"` chooses the attention backend, not the
GEMM route; `attention_backend="auto"` also does not choose that route.

In one reported CUDA run with both PyTorch and NATTEN TF32 disabled, five
previously failing parity cases and their FP64 reference checks passed at the
existing bounds with GEMM disabled. With GEMM enabled, the same five cases
failed those bounds. This result is limited to that setup and test selection:
it neither proves that NATTEN GEMM is incorrect nor establishes that its
differences are harmless for every model, dtype or GPU. GEMM may be faster,
but the performance difference for your workload is not established by these
checks. Validate the selected route on your hardware before relying on its
numerical behavior; see [NATTEN route checks](../testing.md#natten-route-checks).

## NCHW NAT layers and checkpoints

`lightstream.models.nat.NCHWNATLayer` is the streaming-friendly NAT layer. It
uses NCHW tensors, channel-wise layer normalization, explicit streaming-aware
residual additions, and 1x1 convolutions for the two MLP projections. Construct
it with `channels`, `num_heads`, and the usual NAT kernel, dilation, QKV, scale,
and dropout options, or pass an existing NATTEN attention module through the
`attention` argument when converting an existing model.

`NCHWNATBlock` groups successive layers into a stage. Its `blocks` and `downsample` names match the corresponding NHWC model. When loading an original checkpoint, keep the keys and pass the weight dictionary to the model's `load_state_dict`. The pointwise MLP reshapes a two-dimensional `mlp.fc1.weight` or `mlp.fc2.weight` from `(out, in)` to `(out, in, 1, 1)`. Check the reported keys and shapes before using a checkpoint from a different variant.

## Validation

Pico and nano have no pretrained checkpoints. Mini, tiny, small and base can request hosted weights. For optional model parity, use the owner guide in the repository root (`MANUAL_CHECKS.md`, section 4). Start with the one guarded smoke case and compare image gradients, named parameter gradients and optimizer updates. Reserve real attention for compatible CUDA allocations.

See [tile geometry](../tiling_systems.md) for boundary assumptions and [classifier heads](../tutorials/interfaces.md) for pooling a final feature map.

## Factory reference

See the [NAT factory signatures](../api/models.md#nat) for Pico, Tiny and the other variants.
