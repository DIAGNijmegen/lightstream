"""Compare standalone analytical CNN backward geometry with measured geometry.

Run ``python -m examples.tiling.compare_analytical_backward`` from the project
root on a compatible environment.
"""

import argparse
import copy

import torch
from torch import nn

from lightstream.core.analytical_geometry import trace_geometry
from lightstream.core.analytical_geometry.backward import sequential_cache
from lightstream.core.constructor import StreamingConstructor

if __package__:
    from ._measurement import measure
else:
    from _measurement import measure


def make_model():
    """Construct the sequential model used for the comparison.

    Returns
    -------
    torch.nn.Sequential
        A network with stride-one and stride-two convolutions and biases.
    """
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(12, 4, 3, padding=1),
    ).eval()


def compare(name, model, tile_size):
    """Compare geometry and gradients for a model spanning multiple tiles."""
    print(f"\n=== {name} | forward and backward comparison | {tile_size}×{tile_size} tile | CPU ===")
    print("Legacy cache: measured forward and backward geometry.")
    print("Analytical cache: FX forward and backward geometry, with no legacy fields.")
    print("\nSetup for the comparison tile")
    with measure("FX trace and standalone forward/backward cache generation"):
        trace = trace_geometry(model)
        analytical = sequential_cache(trace, tile_size, tile_size)
    options = dict(
        tile_size=tile_size,
        statistics_on_cpu=True,
        copy_to_gpu=False,
        normalize_on_gpu=False,
        verbose=False,
    )
    with measure("Legacy preparation and cache export"):
        legacy = StreamingConstructor(copy.deepcopy(model), **options).prepare_streaming_model()
        measured = legacy.get_tile_cache()
    with measure("Analytical cache installation"):
        fx_engine = StreamingConstructor(
            copy.deepcopy(model), tile_cache=analytical, cache_only=True, **options
        ).prepare_streaming_model()

    print(f"\nBackward Lost at {tile_size}×{tile_size} (legacy | analytical dependency envelope)")
    for name, stats in analytical["net_stats"].items():
        print(f"  {name}: {measured['net_stats'][name]['grad_lost']} | {stats['grad_lost']}")
    print(
        f"  input loss / replay-step constraint: {measured['tile_gradient_lost']} | "
        f"{analytical['tile_gradient_lost']}"
    )
    print(f"  analytical input dependency envelope: {analytical['analytical_input_dependency_lost']}")
    print(f"\nForward Lost at {tile_size}×{tile_size} (legacy | analytical)")
    for name, stats in analytical["net_stats"].items():
        print(f"  {name}: {measured['net_stats'][name]['lost']} | {stats['lost']}")
    print(f"  output: {measured['tile_output_lost']} | {analytical['tile_output_lost']}")

    # Keep full-image and tile dimensions on the same stride-two phase.
    image = torch.randn(1, 3, tile_size + 64, tile_size + 96)
    print(f"\nTiled outputs and gradients vs. untiled reference | image {image.shape[-2]}×{image.shape[-1]}")
    reference_input = image.clone().requires_grad_(True)
    legacy_input = image.clone().requires_grad_(True)
    fx_input = image.clone().requires_grad_(True)
    reference_output = model(reference_input)
    upstream = torch.randn_like(reference_output)
    reference_output.backward(upstream)
    outputs = []
    for label, engine, input_tensor in (
        ("legacy", legacy, legacy_input),
        ("analytical", fx_engine, fx_input),
    ):
        output = engine(input_tensor)
        tile_count = len(engine._forward_state.tiles)
        print(f"{label} forward tiles: {tile_count}")
        if tile_count < 2:
            raise RuntimeError(f"{label} did not cross a tile seam")
        engine.backward(input_tensor, upstream)
        outputs.append((label, output, engine, input_tensor))

    failures = []
    reference_parameters = dict(model.named_parameters())
    for label, output, engine, input_tensor in outputs:
        comparisons = [("output", output, reference_output),
                       ("input gradient", input_tensor.grad, reference_input.grad)]
        parameters = dict(engine.stream_module.named_parameters())
        comparisons.extend(
            (f"{name} gradient", parameters[name].grad, parameter.grad)
            for name, parameter in reference_parameters.items()
        )
        for name, actual, expected in comparisons:
            if actual is None:
                failures.append(f"{label} {name}: missing gradient")
                continue
            if actual.shape == expected.shape:
                error = (actual - expected).abs().max().item()
                print(f"{label} {name}: max absolute error {error:.6g}")
            try:
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            except AssertionError as exc:
                failures.append(f"{label} {name}: {exc}")
    if failures:
        raise AssertionError("\n".join(failures))
    print("Both engines match untiled outputs and gradients.")


def main():
    """Compare a single convolution and a sequential CNN."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-size", type=int, default=128)
    args = parser.parse_args()
    if args.tile_size < 32 or args.tile_size % 2:
        parser.error("--tile-size must be an even integer of at least 32")
    torch.manual_seed(42)
    compare("Single convolution", nn.Sequential(nn.Conv2d(3, 4, 3, padding=1)).eval(), args.tile_size)
    compare("Small CNN", make_model(), args.tile_size)


if __name__ == "__main__":
    main()


