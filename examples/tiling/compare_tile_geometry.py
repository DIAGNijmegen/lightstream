
"""Compare measured and experimental FX forward geometry on CPU.

Run from the repository root with ``python -m examples.tiling.compare_tile_geometry``.
"""

import argparse
import copy
import math

import torch
from torch import nn
from torchvision.models import resnet18

from lightstream.core.analytical_geometry import (
    InvalidTileError,
    apply_forward_geometry,
    trace_geometry,
)
from lightstream.core.constructor import StreamingConstructor
from lightstream.models.resnet.factories import split_resnet

if __package__:
    from ._measurement import measure
else:
    from _measurement import measure


def small_cnn():
    """Build a small CNN with both padded and strided convolutions."""
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 16, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 8, 3, padding=1),
    ).eval()


def compare(name, model, tile_size):
    """Compare geometry and tiled inference for one model and tile size."""
    print(f"\n=== {name} | forward comparison | {tile_size}×{tile_size} tile | CPU ===")
    print("Legacy cache: measured forward and backward geometry.")
    print("Hybrid cache: FX forward geometry plus a copy of the legacy backward fields.")
    print("\nSetup for the comparison tile")
    with measure("FX trace and forward geometry"):
        trace = trace_geometry(model)
        analytical = trace.evaluate(tile_size, tile_size)

    options = dict(
        tile_size=tile_size,
        verbose=False,
        normalize_on_gpu=False,
        statistics_on_cpu=True,
        copy_to_gpu=False,
        add_keep_modules=[nn.BatchNorm2d],
    )
    with measure("Legacy preparation and cache export"):
        legacy = StreamingConstructor(copy.deepcopy(model), **options).prepare_streaming_model()
        measured = legacy.get_tile_cache()
    with measure("Hybrid cache assembly (uses measured backward geometry)"):
        hybrid = apply_forward_geometry(measured, analytical)
    with measure("Hybrid cache installation"):
        engine = StreamingConstructor(
            copy.deepcopy(model), tile_cache=hybrid, cache_only=True, **options
        ).prepare_streaming_model()

    print(f"\nForward Lost at {tile_size}×{tile_size} (legacy | FX)")
    for module_name, (_, value, _) in analytical[0].items():
        old = measured["net_stats"].get(module_name)
        if old is None:
            continue
        new = hybrid["net_stats"][module_name]
        previous = old["lost"]
        marker = "" if previous == value.lost else "  DIFFERENT"
        print(f"  {module_name}: {previous} | {value.lost}{marker}")
        print(
            f"    shape: {old['output_shape']} | {new['output_shape']}; "
            f"input grid stride: {tuple(map(int, old['output_stride'][-2:]))} | "
            f"{tuple(map(int, new['output_stride'][-2:]))}; "
            f"operator stride: {tuple(map(int, old['stride'][-2:]))} | "
            f"{tuple(map(int, new['stride'][-2:]))}"
        )
    marker = "" if measured["tile_output_lost"] == analytical[1].lost else "  DIFFERENT"
    print(f"  output: {measured['tile_output_lost']} | {analytical[1].lost}{marker}")
    print(
        f"Alignment: legacy={measured.get('required_input_alignment')} "
        f"FX={hybrid['required_input_alignment']}"
    )

    alignment = math.lcm(*hybrid["required_input_alignment"])
    # Matching the tile's sampling phase also lets the legacy output-size
    # fallback describe the complete image when its transform chain is absent.
    image = torch.randn(1, 3, tile_size + alignment * 2, tile_size + alignment * 3)
    print(f"\nTiled forward vs. untiled reference | image {image.shape[-2]}×{image.shape[-1]}")
    with torch.no_grad():
        expected = model(image)
        actual_legacy = legacy(image)
        actual_fx = engine(image)
    print(
        f"Output shapes: reference={tuple(expected.shape)} "
        f"legacy={tuple(actual_legacy.shape)} FX={tuple(actual_fx.shape)}"
    )

    failures = []
    for label, actual, streaming in (("legacy", actual_legacy, legacy), ("FX", actual_fx, engine)):
        print(f"{label} tiles: {len(streaming._forward_state.tiles)}")
        if actual.shape == expected.shape:
            print(f"{label} maximum absolute error: {(actual - expected).abs().max().item():.6g}")
        try:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        except AssertionError as exc:
            failures.append(f"{label}: {exc}")
    if not failures:
        print("Both tiled forwards match the untiled output.")
    print("\nFX-only diagnostics (no tiled inference or legacy probe)")
    larger_tile = tile_size + 32
    _, larger_output, _ = trace.evaluate(larger_tile, larger_tile)
    print(
        f"  Trace reuse at {larger_tile}×{larger_tile}: output "
        f"{larger_output.height}×{larger_output.width}, {larger_output.lost}"
    )
    try:
        trace.evaluate(32, 32)
    except InvalidTileError as exc:
        print(f"  32×32 minimum-interior check: {exc}")
    else:
        print("  32×32 minimum-interior check: every FX node retains a valid interior.")
    return [f"{name} {failure}" for failure in failures]


def main():
    """Run both model comparisons and report any numerical differences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tile-size", type=int, default=1920, help="positive multiple of 32 (default: 1920)"
    )
    args = parser.parse_args()
    if args.tile_size <= 0 or args.tile_size % 32:
        parser.error("--tile-size must be a positive multiple of 32")
    torch.manual_seed(42)
    failures = compare("ResNet18", split_resnet(resnet18(weights=None)).eval(), args.tile_size)
    failures.extend(compare("Small CNN", small_cnn(), args.tile_size))
    if failures:
        raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    main()
