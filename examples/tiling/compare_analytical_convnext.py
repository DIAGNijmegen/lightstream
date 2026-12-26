"""Compare ConvNeXt backbones through their final spatial feature stage in FP64."""

import argparse
import os

if __package__:
    from ._options import add_comparison_arguments, comparison_options, require_cuda
else:
    from _options import add_comparison_arguments, comparison_options, require_cuda


ARCHITECTURES = (
    "atto", "atto_ols", "femto", "femto_ols", "pico", "pico_ols",
    "nano", "nano_ols", "tiny", "tiny_hnf", "small", "base", "large",
    "large_mlp", "xlarge", "xxlarge",
)


def make_model(arch="atto"):
    """Construct the same spatial backbone used by the streaming factory.

    Parameters
    ----------
    arch : str, optional
        ConvNeXt variant without the `convnext_` prefix.

    Returns
    -------
    torch.nn.Sequential
        Stem and all four stages, with frozen normalization affine parameters
        and layer scale initialized to one before any backend makes a copy.
    """
    from timm import create_model
    from torch import nn

    from lightstream.core.normalization import freeze_normalization_layers

    backbone = create_model(f"convnext_{arch}", pretrained=False, ls_init_value=1.0)
    model = nn.Sequential(backbone.stem, backbone.stages).eval().double()
    freeze_normalization_layers(model)
    return model


def main():
    """Run the selected comparisons on CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser, trace_weight=True)
    parser.add_argument("--arch", choices=ARCHITECTURES, default="atto",
                        help="ConvNeXt architecture (default: %(default)s)")
    parser.add_argument("--tile-size", type=int, default=3200)
    parser.add_argument("--image-height", type=int, default=3200)
    parser.add_argument("--image-width", type=int, default=3328)
    args = parser.parse_args()
    height, width = args.image_height, args.image_width
    if args.tile_size <= 0 or args.tile_size % 32:
        parser.error("--tile-size must be a positive multiple of 32")
    if any(size < args.tile_size or size % 32 for size in (height, width)):
        parser.error("image dimensions must be multiples of 32 and at least the tile size")
    if (height, width) == (args.tile_size, args.tile_size):
        parser.error("at least one image dimension must exceed the tile size")
    options = comparison_options(parser, args)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    require_cuda(parser)

    import torch
    from timm import list_models

    if __package__:
        from ._comparison import run_comparisons
        from ._probes import parse_weight_probe
    else:
        from _comparison import run_comparisons
        from _probes import parse_weight_probe

    options["weight_probe"] = parse_weight_probe(parser, args.trace_weight)
    if f"convnext_{args.arch}" not in list_models("convnext_*"):
        parser.error(f"your timm installation does not provide convnext_{args.arch}")

    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model = make_model(args.arch)
    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    label = f"ConvNeXt {args.arch} (final feature stage)"
    if not run_comparisons(label, model, image, args.tile_size, **options):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
