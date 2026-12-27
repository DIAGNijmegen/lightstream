# Specialized layer checks

The [owner guide](../../MANUAL_CHECKS.md) covers setup and CUDA preflight. Run the selections below from the repository root. Counts come from the source. A skipped backend leaves its checks open.

## Metadata without a model call

```sh
python -m pytest -ra -v -m cpu_safe tests/layers
```

Expect 66 cases covering parameter identity, device and dtype metadata, state keys, hook removal, lifecycle coordinates, synthetic border masks and invalid configurations. The architecture checks use shape-only parameters and reject module execution and attention creation. The attention support check gives the probe a rectangular mask and a zero or NaN output. Its expected losses come from adding the declared support to the four input margins.

## CUDA comparisons

After CUDA preflight, select the ordinary cases independently of compilation, autocast and vendor checks.

```sh
python -m pytest -ra -v -m "cuda and not natten and not cuda_integration" tests/layers
```

Expect 73 cases. Compare stitched outputs, input and parameter derivatives, and optimizer steps where applicable. A seam-only discrepancy can identify a missing halo contribution. Check repeated image ownership and the coordinate grid of each backward bound. The [FP64 guide](../README.md#fp64-verification) describes bounded diagnosis.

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

T40 keeps the original test paths and assertions. Legacy measurement remains visible until T47. The synthetic attention border observer, normalization setup and upsampling records still use the T35 geometry probe. Preserve their input-domain, stride, mode and gradient guarantees through analytical checks before retiring those helpers. The historical replay predicate case now checks callback placement and cleanup alongside the type assertions.
