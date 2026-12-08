# Test guide

Tests are grouped by the part of Lightstream they exercise:

- `engine/`: tiling, output assembly, saliency, and engine-to-reducer behavior. Shared fixtures for the split SCNN tests live in `engine/helpers.py`.
- `layers/`: public layer exports, layer implementations, statistics probes, and neighborhood attention.
- `reducers/`: reducer formulas, adapters, masks, and spatial memory.
- `models/`: model constructors and variants.
- `modules/`: distributed cache behavior.

The interface refactor's focused CPU checks run with
`python -m pytest -ra tests/modules`. The Lightning/Gloo integration test starts
two real CPU workers with a bounded subprocess timeout, checks cold/warm/stale
cache ownership, and propagates rank-zero setup and peer installation errors.
It also checks rank-specific backbone-construction failures through the direct
engine factory. These are preparation and inference checks, not a proof of
distributed classifier-training equivalence.

For a bounded single-GPU smoke test in a compatible NATTEN environment, run:

```sh
LIGHTSTREAM_REQUIRE_NATTEN=1 timeout 300 python -m pytest -ra tests/layers/test_natten_gpu_smoke.py
```

This verifies actual CUDA execution through the public preparation API, full
versus tiled outputs, input and parameter gradients, and one SGD step. Missing
CUDA or NATTEN is an error when the environment variable is set. This check is
separate from the two-process CPU/Gloo tests and requires only one GPU.

Run the optional NATTEN production backend tests with `python -m pytest -ra tests/layers/test_streamingneighborhoodattention.py`; CI sets `LIGHTSTREAM_REQUIRE_NATTEN=1` to require the backend.

For a quick subsystem check, run `python -m pytest tests/engine` (or replace `engine` with `layers`, `reducers`, `models`, or `modules`).
