"""Independent native-versus-streaming CUDA reference and diagnostics.

Use a deterministic CUDA model and supply the same upstream gradient for both
paths. Deep copies preserve parameter ties within each model while leaving the
native oracle untouched by streaming installation. Callers choose tolerances
appropriate to the dtype and operation; the helper never adjusts them.
"""

import copy
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from lightstream.core.engine.streaming_engine import StreamingEngine
from tests.helpers.numerical_diagnostics import describe, reduction_evidence, spatial_grid


@dataclass
class Result:
    """Outputs and gradients captured from one execution."""

    output: object
    input_gradient: object
    parameter_gradients: dict


def _copy_models(model, training):
    """Copy the native model twice, preserving sharing within each copy."""
    return (copy.deepcopy(model).train(training),
            copy.deepcopy(model).train(training))


def _snapshot(tensor):
    return None if tensor is None else tensor.detach().clone()


def _preflight(reference, actual, path, tile_shape):
    try:
        return list(_leaves(reference, actual, path))
    except AssertionError as error:
        raise AssertionError(f"{error}; tile_shape={tile_shape}") from error


def run_pair(model, image, upstream, *, tile_shape, seed=0, training=False):
    """Run independent full-image and tiled models on identical CUDA data.

    Parameters
    ----------
    model : torch.nn.Module
        Uninstalled native model; shared parameters are retained in each copy.
    image, upstream : torch.Tensor
        CUDA input and matching output gradient on the model device. Values are cloned per execution.
    tile_shape : tuple
        Streaming tile shape in NCHW units, included in mismatch diagnostics.
    seed : int
        Identical random seed for each path.
    training : bool
        Explicit mode for both copies; stochastic replay remains unsupported.

    Returns
    -------
    tuple of Result
        Native oracle and streamed results, respectively.
    """
    _require_cuda(model, image, upstream)
    native, tiled = _copy_models(model, training)
    reference, _ = _native(native, image, upstream, seed)
    actual, _, _ = _stream(tiled, image, upstream, seed, tile_shape, reference)
    return reference, actual


def _require_cuda(model, image, upstream):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for model equivalence")
    if image.device.type != "cuda" or upstream.device != image.device:
        raise ValueError("image and upstream must share a CUDA device")
    for value in list(model.parameters()) + list(model.buffers()):
        if value.device != image.device:
            raise ValueError("model parameters and buffers must share the CUDA input device")


def _capture(model, probe, tiled):
    if probe is None:
        return nullcontext()
    from examples.tiling._probes import capture_weight_gradient
    return capture_weight_gradient(model, probe, tiled=tiled)


def _native(native, image, upstream, seed, mask=None, probe=None):
    native_input = image.detach().clone().requires_grad_()
    native.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with _capture(native, probe, False) as trace:
        native_output = native(native_input) if mask is None else native(native_input, mask=mask)
        torch.autograd.backward(native_output, upstream.clone())
    reference = Result(
        _snapshot(native_output), _snapshot(native_input.grad),
        {name: _snapshot(p.grad) for name, p in native.named_parameters()},
    )
    return reference, trace


def _stream(tiled, image, upstream, seed, tile_shape, reference, mask=None, probe=None,
            collect_grid=False):
    tiled_input = image.detach().clone().requires_grad_()
    training = tiled.training
    engine = StreamingEngine(
        tiled, tile_shape=tile_shape, deterministic=True, saliency=True,
        copy_to_gpu=False, statistics_on_cpu=False, normalize_on_gpu=False,
    )
    installed = engine.stream_module
    installed.train(training)
    installed.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    tiled_output = engine(tiled_input, mask=mask)
    _preflight(reference.output, tiled_output, "output", tile_shape)
    grid = spatial_grid(engine, image) if collect_grid else None
    with _capture(installed, probe, True) as trace:
        engine.backward(tiled_input, upstream.clone(), mask=mask)
    actual = Result(
        _snapshot(tiled_output), _snapshot(tiled_input.grad),
        {name: _snapshot(p.grad) for name, p in installed.named_parameters()},
    )
    return actual, trace, grid


def _leaves(reference, actual, path):
    if type(reference) is not type(actual):
        raise AssertionError(f"{path}: structure differs: {type(reference)} vs {type(actual)}")
    if isinstance(reference, dict):
        if list(reference) != list(actual):
            raise AssertionError(f"{path}: keys differ: {list(reference)} vs {list(actual)}")
        for key in reference:
            yield from _leaves(reference[key], actual[key], f"{path}.{key}")
    elif isinstance(reference, (tuple, list)):
        if len(reference) != len(actual):
            raise AssertionError(f"{path}: length differs: {len(reference)} vs {len(actual)}")
        for index, (left, right) in enumerate(zip(reference, actual)):
            yield from _leaves(left, right, f"{path}[{index}]")
    elif reference is None:
        yield path, reference, actual
    elif isinstance(reference, torch.Tensor):
        if reference.shape != actual.shape:
            raise AssertionError(f"{path}: shape differs: {reference.shape} vs {actual.shape}")
        if reference.dtype != actual.dtype:
            raise AssertionError(f"{path}: dtype differs: {reference.dtype} vs {actual.dtype}")
        yield path, reference, actual
    else:
        raise AssertionError(f"{path}: unsupported leaf {type(reference)}")


def assert_equivalent(reference, actual, *, rtol, atol, tile_shape, grid=None, diagnose=None):
    """Compare structure and gradient presence before values, with locations.

    Report up to three failures ranked by normalized tolerance violation.
    An optional diagnostic may trace one weight. It cannot change a failure.
    """
    pairs = []
    for name in ("output", "input_gradient", "parameter_gradients"):
        pairs.extend(_preflight(
            getattr(reference, name), getattr(actual, name), name, tile_shape,
        ))
    failures = []
    peaks = {}
    for path, left, right in pairs:
        if left is None:
            continue
        if not bool((torch.isfinite(left) & torch.isfinite(right)).all()):
            raise AssertionError(f"{path}: nonfinite value; tile_shape={tile_shape}")
        if not left.numel():
            continue
        group = path.split(".")[0].split("[")[0]
        peaks[group] = max(peaks.get(group, 0.0), float((left - right).abs().max()))
        close = torch.isclose(right, left, rtol=rtol, atol=atol, equal_nan=False)
        if not bool(close.all()):
            failures.append(describe(path, left, right, rtol, atol, grid))
    if not failures:
        return peaks
    failures.sort(key=lambda row: row[0], reverse=True)
    messages = [row[3] for row in failures[:3]]
    for _, path, index, _ in failures:
        if diagnose and path.startswith("parameter_gradients.") and len(index) == 4:
            try:
                messages.append(diagnose(path.split(".", 1)[1], index))
            except Exception as error:
                messages.append(f"trace unavailable: {error}")
            break
    raise AssertionError("; ".join(messages) + f"; tile_shape={tile_shape}")


def check_fp64_tiles(model, image, upstream, sizes, *, mask=None, seed=43):
    """Reuse a CUDA reference across square tiles for same-resolution fixtures.

    Each streaming run receives a fresh copy. On failure, a single additional
    instrumented comparison can explain a convolution reduction, never pass it.
    """
    _require_cuda(model, image, upstream)
    tensors = (image, upstream, *model.parameters(), *model.buffers())
    if any(t.is_floating_point() and t.dtype != torch.float64 for t in tensors):
        raise ValueError("FP64 is required")
    if mask is not None and mask.device != image.device:
        raise ValueError("mask must use the CUDA input device")
    reference, _ = _native(copy.deepcopy(model).eval(), image, upstream, seed, mask)
    peaks = {}
    for size in sizes:
        tile = (*image.shape[:2], size, size)
        actual, _, grid = _stream(copy.deepcopy(model).eval(), image, upstream, seed,
                                  tile, reference, mask, collect_grid=True)

        def trace_weight(name, index):
            from examples.tiling._probes import WeightProbe

            layer, _, kind = name.rpartition(".")
            if kind != "weight":
                return "unsupported weight parameter"
            probe = WeightProbe(layer, index)
            native, tiled = _copy_models(model, False)
            left, a = _native(native, image, upstream, seed, mask, probe)
            right, b, _ = _stream(tiled, image, upstream, seed, tile, left, mask, probe)
            values = [float(result.parameter_gradients[name][index])
                      for result in (reference, actual, left, right)]
            if values[:2] != values[2:]:
                return "inconclusive: traced values changed during diagnostic replay"
            return reduction_evidence(a, b, values[0], values[1], grid)

        for result in (reference, actual):
            if result.input_gradient is None:
                raise AssertionError(f"missing input gradient; tile_shape={tile}")
            for name, parameter in model.named_parameters():
                gradient = result.parameter_gradients[name]
                if (gradient is None) == parameter.requires_grad:
                    raise AssertionError(f"unexpected gradient presence for {name}; tile_shape={tile}")
        metrics = assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11,
                                    tile_shape=tile, grid=grid, diagnose=trace_weight)
        for key, peak in metrics.items():
            peaks[key] = max(peaks.get(key, 0.0), peak)
    return peaks
