"""An untiled FP64 reference, one installed copy per grid, and SGD parity."""

from copy import deepcopy

import torch

from lightstream import prepare_streaming
from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache import encode_analytical_cache
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import production_registry
from tests.helpers.equivalence import Result, assert_equivalent
from tests.helpers.numerical_diagnostics import spatial_grid


def _leaves(heads):
    """Enumerate public tensors in native container order, independently of FX."""
    if isinstance(heads, dict):
        for head in heads.values():
            yield from _leaves(head)
    elif isinstance(heads, (list, tuple)):
        for head in heads:
            yield from _leaves(head)
    else:
        yield heads


def _upstream(heads):
    """Use separate signed gradients per public leaf, including pooled heads."""
    if isinstance(heads, dict):
        return {key: _upstream(value) for key, value in heads.items()}
    if isinstance(heads, (list, tuple)):
        return type(heads)(_upstream(value) for value in heads)
    return torch.randn_like(heads)


def _snapshot(model, source, outputs):
    gradients = {name: p.grad for name, p in model.named_parameters()}
    assert source.grad is not None, "missing input gradient"
    for name, value in gradients.items():
        assert value is not None, f"missing parameter gradient: {name}"
    return Result(outputs, source.grad, gradients)


def _step(optimizer, model):
    """Measure one pre-bound optimizer step by parameter name."""
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.step()
    return {name: p.detach() - before[name] for name, p in model.named_parameters()}


def _check_origins(state, image, size):
    """Verify both axes independently, including the actual displaced final corner."""
    height, width = image.shape[-2:]
    starts = [(y, x) for y, x, _ in state.tiles]
    rows = sorted({y for y, _ in starts})
    cols = sorted({x for _, x in starts})
    assert starts == [(y, x) for y in rows for x in cols]
    assert starts[0] == (0, 0)
    assert starts[-1] == (max(0, height - size), max(0, width - size))
    for axis, length, step in (
        (rows, height, state.plan.valid_input_height),
        (cols, width, state.plan.valid_input_width),
    ):
        if length <= size:
            assert axis == [0]
        else:
            assert all(0 < right - left <= step for left, right in zip(axis, axis[1:]))
            if (length - size) % step:
                assert 0 < axis[-1] - axis[-2] < step


def compare_tiles(native, image, sizes, *, mask=None, check_heads=None, native_forward=None,
                  registry=None, strict_sizes=()):
    """Compare every public leaf and gradient against one untouched reference.

    The native model uses ordinary autograd and no installation. Both SGD
    optimizers bind before preparation so replacing a live parameter is visible
    even if its numerical gradient happens to match.
    """
    assert image.is_cuda and image.dtype == torch.float64 and not native.training
    assert mask is None or mask.device == image.device
    assert all(value.device == image.device and value.dtype == image.dtype
               for value in native.parameters())
    initial = deepcopy(native)
    reference_optimizer = torch.optim.SGD(native.parameters(), lr=0.03125)
    source = image.detach().clone().requires_grad_()
    if native_forward is None:
        native_forward = native
    expected = native_forward(source) if mask is None else native_forward(source, mask=mask)
    upstream = _upstream(expected)
    torch.autograd.backward(tuple(_leaves(expected)), tuple(_leaves(upstream)))
    reference = _snapshot(native, source, expected)
    expected_delta = _step(reference_optimizer, native)
    assert any(torch.count_nonzero(value) for value in expected_delta.values())

    for size in sizes:
        installed = deepcopy(initial)
        original = dict(installed.named_parameters())
        optimizer = torch.optim.SGD(installed.parameters(), lr=0.03125)
        options = {}
        if size in strict_sizes:
            # Encode a separate trace so the public strict path has to bind live
            # modules from the optimizer's model to the supplied data-only plan.
            provider = production_registry() if registry is None else registry
            trace = trace_calls(deepcopy(initial), provider)
            cache = encode_analytical_cache(trace, bind_calls(trace), (size, size), image.shape[1])
            options = {"tile_cache": cache, "cache_only": True}
        engine = prepare_streaming(
            installed, tile_size=size, registry=registry, saliency=True,
            diagnose_saliency_assembly=True, copy_to_gpu=False, normalize_on_gpu=False,
            statistics_on_cpu=False, verbose=False, deterministic=True, **options,
        )
        try:
            assert engine._analytical_cache_generated is (size not in strict_sizes)
            assert engine.device == image.device and engine.dtype == image.dtype
            engine.debug_reducer_replay = True
            names = dict(engine.stream_module.named_parameters())
            assert names.keys() == original.keys()
            for name, parameter in names.items():
                assert parameter is original[name], name
            tiled = image.detach().clone().requires_grad_()
            with torch.no_grad():
                actual = engine(tiled, mask=mask)
            state = engine._forward_state
            _check_origins(state, image, size)
            if check_heads is not None:
                check_heads(engine, actual)
            grid = spatial_grid(engine, image)
            engine.backward(tiled, deepcopy(upstream), mask=mask)
            assert state.phase == "idle" and not state.reducer_states
            assert engine.saliency_coverage_map.shape == image.shape
            assert engine.saliency_coverage_map.all()
            assert engine.saliency_map.dtype == torch.float64 and engine.saliency_map.device.type == "cpu"
            observed = _snapshot(engine.stream_module, tiled, actual)
            shape = (1, 3, size, size)
            # Reordering FP64 tile reductions is the only permitted arithmetic drift.
            assert_equivalent(reference, observed, rtol=1e-10, atol=1e-11, tile_shape=shape, grid=grid)
            torch.testing.assert_close(engine.saliency_map, source.grad.cpu(), rtol=1e-10, atol=1e-11)
            delta = _step(optimizer, engine.stream_module)
            assert_equivalent(Result(expected_delta, None, {}), Result(delta, None, {}),
                              rtol=1e-10, atol=1e-11, tile_shape=shape)
        finally:
            engine.release_slide_state()
            restored = engine.restore_analytical()
        assert restored is installed
        for name, parameter in restored.named_parameters():
            assert parameter is original[name], name
