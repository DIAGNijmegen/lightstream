"""Compare NCHW NAT backbones through their final normalized feature map."""

import argparse
import os

if __package__:
    from ._options import add_comparison_arguments, comparison_options, resolve_device
else:
    from _options import add_comparison_arguments, comparison_options, resolve_device


ARCHITECTURES = ("pico", "nano", "mini", "tiny", "small", "base")


def main():
    """Run the selected untiled and tiled NAT comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_arguments(parser, trace_weight=True)
    parser.add_argument("--arch", choices=ARCHITECTURES, default="pico",
                        help="NAT backbone (default: %(default)s)")
    parser.add_argument("--attention-backend", choices=("natten", "flex", "auto"), default="natten",
                        help="neighborhood attention implementation (default: %(default)s)")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64",
                        help="comparison precision; backend support varies (default: %(default)s)")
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
    options = comparison_options(parser, args)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    resolve_device(parser, args, attention=True)

    import torch

    from lightstream.core.layers import NeighborhoodAttention2D
    from lightstream.models import nat

    if __package__:
        from ._comparison import run_comparisons
        from ._probes import parse_weight_probe
    else:
        from _comparison import run_comparisons
        from _probes import parse_weight_probe

    options["weight_probe"] = parse_weight_probe(parser, args.trace_weight)

    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model = getattr(nat, f"nchw_nat_{args.arch}")(
        pretrained=False, attention_backend=args.attention_backend, attention_compile="eager",
    ).eval()
    attention = next(module for module in model.modules() if isinstance(module, NeighborhoodAttention2D))
    backend = attention.attention_backend
    if backend == "natten":
        import natten

        # Use the same unfused path as the NAT attention comparison.
        natten.use_tf32_in_gemm_na(False)
        natten.use_fused_na(False)
        natten.use_fna(False)
        natten.use_gemm_na(True)

    image = torch.randn(1, 3, height, width, dtype=getattr(torch, args.dtype), device=args.device)
    label = f"NAT {args.arch} (final feature stage, {backend})"
    if not run_comparisons(label, model, image, args.tile_size, **options):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
