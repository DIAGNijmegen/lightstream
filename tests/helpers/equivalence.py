"""Independent native-versus-streaming CUDA reference and diagnostics.

Use a deterministic CUDA model and supply the same upstream gradient for both
paths. Deep copies preserve parameter ties within each model while leaving the
native oracle untouched by streaming installation. Callers choose tolerances
appropriate to the dtype and operation; the helper never adjusts them.
"""

import copy
from dataclasses import dataclass

import torch

from lightstream.core.engine.streaming_engine import StreamingEngine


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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for model equivalence")
    if image.device.type != "cuda" or upstream.device != image.device:
        raise ValueError("image and upstream must share a CUDA device")
    for value in list(model.parameters()) + list(model.buffers()):
        if value.device != image.device:
            raise ValueError("model parameters and buffers must share the CUDA input device")
    native, tiled = _copy_models(model, training)
    native_input = image.detach().clone().requires_grad_()
    tiled_input = image.detach().clone().requires_grad_()
    torch.manual_seed(seed)
    native_output = native(native_input)
    torch.autograd.backward(native_output, upstream.clone())
    reference = Result(
        _snapshot(native_output), _snapshot(native_input.grad),
        {name: _snapshot(p.grad) for name, p in native.named_parameters()},
    )
    engine = StreamingEngine(
        tiled, tile_shape=tile_shape, deterministic=True, saliency=True,
        copy_to_gpu=False, statistics_on_cpu=False, normalize_on_gpu=False,
    )
    installed = engine.stream_module
    installed.train(training)
    installed.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    tiled_output = engine(tiled_input)
    _preflight(reference.output, tiled_output, "output", tile_shape)
    engine.backward(tiled_input, upstream.clone())
    actual = Result(
        _snapshot(tiled_output), _snapshot(tiled_input.grad),
        {name: _snapshot(p.grad) for name, p in installed.named_parameters()},
    )
    return reference, actual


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


def assert_equivalent(reference, actual, *, rtol, atol, tile_shape):
    """Compare structure and gradient presence before values, with locations.

    Reports the first failing output head or named parameter, the first failing
    coordinate, maximum absolute and relative discrepancy, and tile settings.
    Missing gradients are distinct from zero gradients.
    """
    pairs = []
    for name in ("output", "input_gradient", "parameter_gradients"):
        pairs.extend(_preflight(
            getattr(reference, name), getattr(actual, name), name, tile_shape,
        ))
    for path, left, right in pairs:
        if left is None:
            continue
        close = torch.isclose(right, left, rtol=rtol, atol=atol, equal_nan=False)
        if not bool(close.all()):
            indices = (~close).nonzero()
            coordinate = tuple(indices[0].tolist())
            difference = (left - right).abs()
            relative = difference / left.abs().clamp_min(torch.finfo(left.dtype).tiny)
            raise AssertionError(
                f"{path}: mismatch at {coordinate}; max abs={difference.max().item():.6g}, "
                f"max rel={relative.max().item():.6g}; tile_shape={tile_shape}"
            )
