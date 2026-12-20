"""Compare ResNet feature extractors in FP64 with legacy and analytical tiling.

Run from the repository root with
``python -m examples.tiling.compare_analytical_resnet``.
"""

import argparse

import torch
from torch import nn
from torchvision.models import resnet18, resnet34, resnet50

from lightstream.models.resnet.factories import split_resnet

if __package__:
    from ._comparison import add_comparison_arguments, comparison_options, run_comparisons
    from ._probes import add_weight_probe_argument, parse_weight_probe
else:
    from _comparison import add_comparison_arguments, comparison_options, run_comparisons
    from _probes import add_weight_probe_argument, parse_weight_probe


BUILDERS = {18: resnet18, 34: resnet34, 50: resnet50}


def main():
    """Run the selected ResNet feature extractor comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser)
    add_weight_probe_argument(parser)
    parser.add_argument("--arch", type=int, choices=BUILDERS, default=18,
                        help="ResNet architecture (default: %(default)s)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="FP64 evaluation device (default: %(default)s)")
    parser.add_argument("--diagnose-cuda", action="store_true",
                        help="repeat legacy on CUDA (CUDA-specific form of --repeat-legacy)")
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
    if args.diagnose_cuda and args.device != "cuda":
        parser.error("--diagnose-cuda requires --device cuda")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    args.repeat_legacy |= args.diagnose_cuda
    probe = parse_weight_probe(parser, args.trace_weight)
    options = comparison_options(parser, args, weight_probe=probe)

    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model = split_resnet(BUILDERS[args.arch](weights=None)).eval().double()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.requires_grad_(False)
    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    ok = run_comparisons(f"ResNet{args.arch} feature extractor (through layer4)", model, image,
                         args.tile_size, keep_modules=(nn.BatchNorm2d,), **options)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
