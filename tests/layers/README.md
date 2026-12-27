# Specialized layer checks

The [owner guide](../../MANUAL_CHECKS.md) covers setup and CUDA preflight. Run the selections below from the repository root. Counts come from the source. A skipped backend leaves its checks open.

## Metadata without a model call

```sh
python -m pytest -ra -v -m cpu_safe tests/layers
```

Expect 77 metadata passes with 86 device cases deselected covering parameter identity, device and dtype metadata, state keys, cleanup, lifecycle coordinates, synthetic border masks and invalid configurations. The architecture checks use shape-only parameters and reject module execution and attention creation. The neighborhood geometry oracle uses residue classes and a shifted final crop. The ordinary provider must reject non-unit dilation. At T40 the same broad metadata selector had 66 passes and 97 deselections.

## CUDA comparisons

After CUDA preflight, select the ordinary cases independently of compilation, autocast and vendor checks.

```sh
python -m pytest -ra -v -m "cuda and not natten and not cuda_integration" tests/layers
```

Expect 63 cases. Compare stitched outputs, input and parameter derivatives, and optimizer steps where applicable. A seam-only discrepancy can identify a missing halo contribution. Check repeated image ownership and the coordinate grid of each backward bound. The [FP64 guide](../README.md#fp64-verification) describes bounded diagnosis.

### Optional CUDA controls

```sh
python -m pytest -ra -v -m "cuda_integration and not natten" tests/layers/test_streamingneighborhoodattention.py
python -m pytest -ra -v -m "cuda_integration and not natten" tests/layers/test_streaminglayerscale.py
```

Each command selects one case. The first requires BF16 hardware and checks replay after leaving explicit autocast with a local linear stand-in. The second requires a working CUDA Inductor and Triton toolchain. It compiles a streaming scale with a full graph and compares both derivatives to the broadcast product in FP64. Exact powers of two keep this comparison independent of summation order.

### Real attention on Stephan's GPU only

Follow [the real NATTEN preflight](../../MANUAL_CHECKS.md#4-real-natten-on-cuda). Use the pinned build and timm. Keep the one-case smoke separate from the 21-case parity matrix. In a POSIX shell:

```sh
LIGHTSTREAM_REQUIRE_NATTEN=1 python -m pytest -ra -v -m natten tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward
LIGHTSTREAM_REQUIRE_NATTEN=1 python -m pytest -ra -v -m natten tests/layers/test_streamingneighborhoodattention.py
```

The smoke checks the actual backend input device. The extended selection covers manual halos, sparse queries on seams, shifted last tiles, optimizer updates and independent reset across two cycles. Investigate relative bias and key/value halo gradients separately from query ownership.

## Measurement migration

T47 replaces the dilated-convolution and interpolation observers with explicit formulas for stride, extent, overlap and backward support. The pointwise, merge and normalization controls preserve parameter identity, branch order and disable/restore behavior. Four measured-only assertions are recorded in the historical inventory. One private geometry rule covers five real dilation-two parity cases under the owner-only backend marker. The controls compare the same values and gradients at their previous tolerances. The optional module is loaded only after GPU preflight.
