"""Compare ResNet feature extractors in FP64 with analytical and untiled execution.

Run from the repository root with
``python -m examples.tiling.compare_analytical_resnet``.
"""

import argparse

if __package__:
    from ._options import add_comparison_arguments, comparison_options, resolve_device
else:
    from _options import add_comparison_arguments, comparison_options, resolve_device


def main():
    """Run the selected ResNet feature extractor comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser, trace_weight=True)
    parser.add_argument("--arch", type=int, choices=(18, 34, 50), default=18,
                        help="ResNet architecture (default: %(default)s)")
    parser.add_argument("--tile-size", type=int, default=2560)
    parser.add_argument("--image-height", type=int, default=3200)
    parser.add_argument("--image-width", type=int, default=3200)
    args = parser.parse_args()

    height, width = args.image_height, args.image_width
    if args.tile_size <= 0 or args.tile_size % 32:
        parser.error("--tile-size must be a positive multiple of 32")
    if any(size < args.tile_size or size % 32 for size in (height, width)):
        parser.error("image dimensions must be multiples of 32 and at least the tile size")
    if (height, width) == (args.tile_size, args.tile_size):
        parser.error("at least one image dimension must exceed the tile size")
    options = comparison_options(parser, args)
    resolve_device(parser, args)

    import torch
    from torch import nn
    from torchvision.models import resnet18, resnet34, resnet50

    from lightstream.models.resnet.factories import split_resnet

    if __package__:
        from ._comparison import run_comparisons
        from ._probes import parse_weight_probe
    else:
        from _comparison import run_comparisons
        from _probes import parse_weight_probe

    options["weight_probe"] = parse_weight_probe(parser, args.trace_weight)
    builders = {18: resnet18, 34: resnet34, 50: resnet50}

    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model = split_resnet(builders[args.arch](weights=None)).eval().double()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.requires_grad_(False)
    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    ok = run_comparisons(f"ResNet{args.arch} feature extractor (through layer4)", model, image,
                         args.tile_size, **options)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
