"""Compare FP64 tiling for a single convolution and a small CNN on CUDA.

Run from the repository root with
``python -m examples.tiling.compare_analytical_cnn``.
"""

import argparse

if __package__:
    from ._options import add_comparison_arguments, comparison_options, resolve_device
else:
    from _options import add_comparison_arguments, comparison_options, resolve_device


def make_model():
    """Construct the sequential model used for the comparison.

    Returns
    -------
    torch.nn.Sequential
        A network with stride-one and stride-two convolutions and biases.
    """
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(12, 4, 3, padding=1),
    ).eval()


def main():
    """Run the selected comparisons for both convolutional models."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=368)
    parser.add_argument("--image-width", type=int, default=368)
    args = parser.parse_args()
    if args.tile_size < 32 or args.tile_size % 2:
        parser.error("--tile-size must be an even integer of at least 32")
    height, width = args.image_height, args.image_width
    if any(size < args.tile_size or size % 2 for size in (height, width)):
        parser.error("image dimensions must be even and at least the tile size")
    if (height, width) == (args.tile_size, args.tile_size):
        parser.error("at least one image dimension must exceed the tile size")
    options = comparison_options(parser, args)
    resolve_device(parser, args)

    import torch
    from torch import nn

    if __package__:
        from ._comparison import run_comparisons
    else:
        from _comparison import run_comparisons

    torch.manual_seed(42)
    single_conv = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1)).eval()
    cnn = make_model()
    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    single_ok = run_comparisons("Single convolution", single_conv, image, args.tile_size, **options)
    cnn_ok = run_comparisons("Small CNN", cnn, image, args.tile_size, **options)
    if not (single_ok and cnn_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
