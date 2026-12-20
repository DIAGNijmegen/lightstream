"""Compare all five SSHR spatial maps or terminal reductions in FP64."""

import argparse

import torch
from torch import nn

from lightstream.core.normalization import freeze_normalization_layers
from lightstream.models.sshr.model import SSHR, SSHRSpatial

if __package__:
    from ._comparison import add_comparison_arguments, comparison_options, run_comparisons
else:
    from _comparison import add_comparison_arguments, comparison_options, run_comparisons


def main():
    """Run selected parity comparisons on ResNet18-backed SSHR."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser)
    parser.add_argument("--outputs", choices=("maps", "reduced"), default="maps",
                        help="compare segmentation maps or terminal means (default: %(default)s)")
    parser.add_argument("--mask", action="store_true",
                        help="apply the same nonuniform image mask in reduced mode")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tile-size", type=int, default=3072)
    parser.add_argument("--image-height", type=int, default=4608)
    parser.add_argument("--image-width", type=int, default=4608)
    args = parser.parse_args()
    if args.mask and args.outputs != "reduced":
        parser.error("--mask requires --outputs reduced")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    options = comparison_options(parser, args)

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    model_type = SSHR if args.outputs == "reduced" else SSHRSpatial
    model = model_type("resnet18", weights=None).eval()
    freeze_normalization_layers(model)
    model.encoder.m.fc.requires_grad_(False)
    for block in model.decoder.blocks:
        # Exercise the gating and context paths, which the model initializes to zero.
        nn.init.constant_(block.gamma_rect.weight, 0.125)
        nn.init.constant_(block.gamma_context.weight, 0.125)

    # This configuration pools the stride-32 encoder map before rectification.
    pool = model.decoder.blocks[0].rec_block[0]
    alignment = model.feature_strides[-1] * pool.stride
    height, width = args.image_height, args.image_width
    if args.tile_size <= 0 or args.tile_size % alignment:
        parser.error(f"--tile-size must be a positive multiple of {alignment}")
    if any(size < args.tile_size or size % alignment for size in (height, width)):
        parser.error(f"image dimensions must be multiples of {alignment} and at least the tile size")
    if (height, width) == (args.tile_size, args.tile_size):
        parser.error("at least one image dimension must exceed the tile size")

    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    mask = None
    if args.mask:
        mask = torch.zeros((height, width), dtype=torch.bool, device=image.device)
        mask[height // 5 : 4 * height // 5, width // 7 : 6 * width // 7] = True
    label = f"SSHR ResNet18 ({args.outputs}{', masked' if args.mask else ''})"
    if not run_comparisons(label, model, image, args.tile_size, mask=mask,
                           keep_modules=(nn.BatchNorm2d,), **options):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
