"""Compare NCHW NAT backbones through their final normalized feature map in FP64."""

import argparse
import os

import torch

from lightstream.core.layers import NeighborhoodAttention2D
from lightstream.models.nat import (
    nchw_nat_base, nchw_nat_mini, nchw_nat_nano, nchw_nat_pico, nchw_nat_small, nchw_nat_tiny,
)

if __package__:
    from ._comparison import add_comparison_arguments, comparison_options, run_comparisons
    from ._probes import add_weight_probe_argument, parse_weight_probe
else:
    from _comparison import add_comparison_arguments, comparison_options, run_comparisons
    from _probes import add_weight_probe_argument, parse_weight_probe


ARCHITECTURES = {
    "pico": nchw_nat_pico,
    "nano": nchw_nat_nano,
    "mini": nchw_nat_mini,
    "tiny": nchw_nat_tiny,
    "small": nchw_nat_small,
    "base": nchw_nat_base,
}


def main():
    """Run the selected untiled and tiled NAT comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser)
    add_weight_probe_argument(parser)
    parser.set_defaults(legacy_cache_device="cuda")
    parser.add_argument("--arch", choices=ARCHITECTURES, default="pico",
                        help="NAT backbone (default: %(default)s)")
    parser.add_argument("--attention-backend", choices=("natten", "flex", "auto"), default="natten",
                        help="neighborhood attention implementation (default: %(default)s)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="evaluation device (default: %(default)s)")
    parser.add_argument("--tile-size", type=int, default=2560)
    parser.add_argument("--image-height", type=int, default=4800)
    parser.add_argument("--image-width", type=int, default=4800)
    args = parser.parse_args()
    height, width = args.image_height, args.image_width
    if args.tile_size <= 0 or args.tile_size % 32:
        parser.error("--tile-size must be a positive multiple of 32")
    if any(size < args.tile_size or size % 32 for size in (height, width)):
        parser.error("image dimensions must be multiples of 32 and at least the tile size")
    if (height, width) == (args.tile_size, args.tile_size):
        parser.error("at least one image dimension must exceed the tile size")
    if args.device == "cuda" or args.legacy_cache_device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    options = comparison_options(parser, args, weight_probe=parse_weight_probe(parser, args.trace_weight))

    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model = ARCHITECTURES[args.arch](
        pretrained=False, attention_backend=args.attention_backend, attention_compile="eager",
    ).eval()
    attention = next(module for module in model.modules() if isinstance(module, NeighborhoodAttention2D))
    backend = attention.attention_backend
    if backend == "natten":
        import natten

        # Use the same unfused FP64 path as the NAT attention comparison.
        natten.use_tf32_in_gemm_na(False)
        natten.use_fused_na(False)
        natten.use_fna(False)
        natten.use_gemm_na(True)

    image = torch.randn(1, 3, height, width, dtype=torch.float64, device=args.device)
    label = f"NAT {args.arch} (final feature stage, {backend})"
    if not run_comparisons(label, model, image, args.tile_size,
                           keep_modules=(NeighborhoodAttention2D,), **options):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
