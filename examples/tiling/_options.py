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
    """Register CUDA evaluation and FP64 parity options without loading a model."""
    parser.add_argument("--device", choices=("cuda",), default="cuda",
                        help="FP64 evaluation requires CUDA (default: %(default)s)")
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


def require_cuda(parser):
    """Fail before importing a model factory or constructing any model."""
    import torch

    if not torch.cuda.is_available():
        parser.error("FP64 evaluation requires an available CUDA device")
