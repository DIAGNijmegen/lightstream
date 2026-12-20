"""Compare all four WSS segmentation maps or their terminal reductions in FP64."""

import argparse

import torch
from torch import nn

from lightstream.core.normalization import freeze_normalization_layers
from lightstream.models.segment.model import WSS, WSSSpatial

if __package__:
    from ._comparison import add_comparison_arguments, comparison_options, run_comparisons
else:
    from _comparison import add_comparison_arguments, comparison_options, run_comparisons


def main():
    """Run selected parity comparisons on ResNet18-backed WSS."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser)
    parser.add_argument("--outputs", choices=("maps", "reduced"), default="maps",
                        help="compare segmentation maps or terminal pooled predictions (default: %(default)s)")
    parser.add_argument("--mask", action="store_true",
                        help="use a synthetic mask that crosses tile seams in reduced mode")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tile-size", type=int, default=768)
    parser.add_argument("--image-height", type=int, default=1440)
    parser.add_argument("--image-width", type=int, default=1520)
    args = parser.parse_args()
    height, width = args.image_height, args.image_width
    if args.tile_size <= 0 or args.tile_size % 16:
        parser.error("--tile-size must be a positive multiple of 16")
    if any(size < args.tile_size or size % 16 for size in (height, width)):
        parser.error("image dimensions must be multiples of 16 and at least the tile size")
    if (height, width) == (args.tile_size, args.tile_size):
        parser.error("at least one image dimension must exceed the tile size")
    if args.mask and args.outputs != "reduced":
        parser.error("--mask requires --outputs reduced")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    options = comparison_options(parser, args)

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    model = (WSS("resnet18", weights=None, reducer_accumulator_dtype=torch.float64)
             if args.outputs == "reduced" else WSSSpatial("resnet18", weights=None))
    model.eval()
    freeze_normalization_layers(model)
    # WSS runs through layer3 but retains the full ResNet for checkpoint compatibility.
    model.backbone.m.layer4.requires_grad_(False)
    model.backbone.m.fc.requires_grad_(False)
    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    mask = None
    if args.mask:
        mask = torch.zeros((height, width), dtype=torch.bool, device=image.device)
        mask[height // 5 : 4 * height // 5, width // 7 : 6 * width // 7] = True
    label = f"Segment ResNet18 ({args.outputs}{', masked' if args.mask else ''})"
    if not run_comparisons(label, model, image, args.tile_size, mask=mask,
                           keep_modules=(nn.BatchNorm2d,), **options):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
