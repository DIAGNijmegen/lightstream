"""Validate example options before importing model backends or using CUDA."""

import argparse
import math


COMPARISONS = {"analytical-vs-untiled": ("analytical", "untiled")}
BASELINE_ATOL = 1e-11
BASELINE_RTOL = 1e-10
LEGACY_GUIDANCE = (
    "Measured tiling was retired. Run the old revision separately for legacy comparisons "
    "or use --compare analytical-vs-untiled here."
)


class _RetiredOption(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string}: {LEGACY_GUIDANCE}")


def _comparison_name(name):
    if name in ("legacy-vs-untiled", "analytical-vs-legacy"):
        raise argparse.ArgumentTypeError(LEGACY_GUIDANCE)
    return name


def add_comparison_arguments(parser, *, trace_weight=False):
    """Register device selection and parity options without loading a model."""
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="evaluation device (default: %(default)s)")
    parser.add_argument("--compare", action="append", type=_comparison_name, choices=COMPARISONS,
                        help="compare analytical tiling against untiled PyTorch (default)")
    parser.add_argument("--atol", type=float, default=BASELINE_ATOL,
                        help="absolute FP64 tolerance (default: %(default)s)")
    parser.add_argument("--rtol", type=float, default=BASELINE_RTOL,
                        help="relative FP64 tolerance (default: %(default)s)")
    parser.add_argument("--strict", action="store_true",
                        help="fail if the comparison exceeds tolerance")
    parser.add_argument("--verbose", action="store_true",
                        help="include per-layer geometry, tile origins, and more parameter errors")
    parser.add_argument("--per-layer", action="store_true",
                        help="include per-layer geometry and every named parameter gradient")
    if trace_weight:
        parser.add_argument("--trace-weight", nargs="?", const="auto", metavar="auto|LAYER:OUT,IN,ROW,COL",
                            help="trace the worst failing supported weight or specify a coefficient")
    parser.add_argument("--legacy-cache-device", action=_RetiredOption, help=argparse.SUPPRESS)
    parser.add_argument("--legacy-cache-progress", "--no-legacy-cache-progress",
                        "--repeat-legacy", "--diagnose-cuda",
                        action=_RetiredOption, nargs=0, help=argparse.SUPPRESS)


def validate_options(comparisons, atol, rtol):
    """Require the single directed pair and finite, nonnegative tolerances."""
    if any("legacy" in name for name in comparisons):
        raise ValueError(LEGACY_GUIDANCE)
    if tuple(comparisons) != tuple(COMPARISONS):
        raise ValueError("use analytical-vs-untiled")
    if any(not math.isfinite(value) or value < 0 for value in (atol, rtol)):
        raise ValueError("--atol and --rtol must be finite and nonnegative")


def comparison_options(parser, args):
    """Return runner keywords after validating the parsed comparison switches."""
    comparisons = tuple(dict.fromkeys(args.compare or COMPARISONS))
    try:
        validate_options(comparisons, args.atol, args.rtol)
    except ValueError as exc:
        parser.error(str(exc))
    return dict(comparisons=comparisons, atol=args.atol, rtol=args.rtol, strict=args.strict,
                verbose=args.verbose, per_layer=args.per_layer)


def select_device(requested, cuda_available, *, dtype="float64", attention=False):
    """Select a device or reject unsupported manual-example combinations."""
    device = ("cuda" if cuda_available else "cpu") if requested == "auto" else requested
    if device == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested but is unavailable")
    if attention and device != "cuda":
        raise ValueError("neighborhood attention requires CUDA; auto cannot fall back to CPU")
    if device == "cpu" and dtype == "float16":
        raise ValueError("float16 CPU comparisons are unsupported; select float32 or float64")
    return device


def resolve_device(parser, args, *, attention=False):
    """Resolve the manual example device before constructing a model."""
    import torch

    try:
        args.device = select_device(args.device, torch.cuda.is_available(), attention=attention)
    except ValueError as exc:
        parser.error(str(exc))
    return args.device