# Test guide

Tests are grouped by the part of Lightstream they exercise:

- `engine/`: tiling, output assembly, saliency, and engine-to-reducer behavior. Shared fixtures for the split SCNN tests live in `engine/helpers.py`.
- `layers/`: public layer exports, layer implementations, statistics probes, and neighborhood attention.
- `reducers/`: reducer formulas, adapters, masks, and spatial memory.
- `models/`: model constructors and variants.
- `modules/`: distributed cache behavior.

Run the optional NATTEN production backend tests with `python -m pytest -ra tests/layers/test_streamingneighborhoodattention.py`; CI sets `LIGHTSTREAM_REQUIRE_NATTEN=1` to require the backend.

For a quick subsystem check, run `python -m pytest tests/engine` (or replace `engine` with `layers`, `reducers`, `models`, or `modules`).
