"""Shared setup, measurements and reports for gradient examples."""

from __future__ import annotations

from time import perf_counter
import torch
from saliency_diagnostics import compare_saliency_candidates
from tiling._options import select_device



def add_common_args(
    parser, tile_size, input_size, *, rtol=1e-4, atol=1e-6, saliency_diagnostics=True
):
    """Add the shared comparison options."""
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "float64"), default="float64"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile-size", type=int, default=tile_size)
    parser.add_argument("--input-size", type=int, default=input_size)
    parser.add_argument("--no-input-grad", dest="input_grad", action="store_false")
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print additional traversal, saliency and NAT parameter details",
    )
    if saliency_diagnostics:
        parser.add_argument("--input-grad-rtol", type=float, default=rtol)
        parser.add_argument("--input-grad-atol", type=float, default=atol)
        parser.add_argument("--diagnose-saliency-assembly", action="store_true")
        parser.add_argument("--verbose-saliency-coordinates", action="store_true")


def setup(args, *, require_attention=False):
    """Seed and resolve the selected device and dtype."""
    torch.manual_seed(args.seed)
    try:
        selected = select_device(args.device, torch.cuda.is_available(), dtype=args.dtype,
                                 attention=require_attention)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    device = torch.device(selected)
    dtype = getattr(torch, args.dtype)
    print(
        f"device={device}, dtype={dtype}, tile_size={args.tile_size}, input_size={args.input_size}"
    )
    return device, dtype


def place_engine(engine, device, dtype):
    """Move engine and synchronize its normalization metadata."""
    engine.to(device=device, dtype=dtype)
    engine.device, engine.dtype = device, dtype
    engine.mean = engine.mean.to(device=device, dtype=dtype)
    engine.std = engine.std.to(device=device, dtype=dtype)
    return engine


def freeze_batchnorm(module):
    """Freeze batch normalization without changing other normalization layers."""
    for layer in module.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()
            for param in layer.parameters():
                param.requires_grad_(False)


def snapshot(module):
    """Copy available named gradients before the next backward pass."""
    return {
        name: p.grad.detach().clone()
        for name, p in module.named_parameters()
        if p.grad is not None
    }


def sync(device):
    """Synchronize CUDA work for accurate timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(device, function):
    """Time a callable, synchronizing device work at both boundaries."""
    sync(device)
    start = perf_counter()
    result = function()
    sync(device)
    return result, perf_counter() - start


def begin_measure(device):
    """Start a synchronized timing interval and reset total live peak allocation."""
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return perf_counter()


def end_measure(start, device):
    """Finish timing and return peak total live CUDA allocation."""
    sync(device)
    peak = (
        f"{torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB"
        if device.type == "cuda"
        else "n/a (CPU)"
    )
    return perf_counter() - start, peak


def tolerance_difference(label, left, right, rtol, atol, *, verbose=True):
    """Measure finite tensor differences and evaluate the requested tolerance."""
    if left.shape != right.shape:
        raise ValueError(f"{label}: shape mismatch {left.shape} vs {right.shape}")
    diff = (left - right).abs()
    maximum = diff.max().item() if diff.numel() else 0.0
    mean = diff.mean().item() if diff.numel() else 0.0
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    passed = finite and torch.allclose(left, right, rtol=rtol, atol=atol)
    if verbose:
        print(
            f"{label}: mean_abs={mean:.6e}, max_abs={maximum:.6e}, finite={finite}, pass={passed} (rtol={rtol:g}, atol={atol:g})"
        )
    return maximum, passed


def report_tensor(label, left, right):
    """Print absolute error for equally shaped tensors."""
    if left.shape != right.shape or left.dtype != right.dtype:
        print(
            f"{label}: FAIL shape/dtype mismatch: "
            f"{tuple(left.shape)} {left.dtype} vs {tuple(right.shape)} {right.dtype}"
        )
        return False
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    if not finite:
        print(f"{label}: FAIL nonfinite values")
        return False
    diff = (left.detach() - right.detach()).abs()
    if not bool(torch.isfinite(diff).all()):
        print(f"{label}: FAIL nonfinite difference")
        return False
    mean = diff.mean().item() if diff.numel() else 0.0
    maximum = diff.max().item() if diff.numel() else 0.0
    print(
        f"{label}: REVIEW (diagnostic only; no tolerance) "
        f"mean abs diff={mean:.6e}, max abs diff={maximum:.6e}, "
        f"sum abs diff={diff.sum().item():.6e}"
    )
    return True


def finish_comparison(ok):
    """Exit on definite failures; leave finite diagnostic results for review."""
    if not ok:
        print("Comparison: FAIL")
        raise SystemExit(
            "Comparison failed: missing, invalid, or outside-tolerance diagnostics"
        )
    print("Comparison: REVIEW (diagnostic comparisons have no numerical pass criteria)")


def missing_input_gradients(streaming, normal):
    """Report missing input-gradient sides and return whether any are absent."""
    missing = [
        side for side, value in (("streaming", streaming), ("normal", normal))
        if value is None
    ]
    if missing:
        print(f"Input gradient: FAIL MISSING {', '.join(missing)}")
    return bool(missing)


def align_input_gradient(saliency, reference):
    """Accept matching shapes or a single leading singleton wrapper."""
    if saliency.shape == reference.shape:
        return saliency
    if (
        saliency.ndim == reference.ndim + 1
        and saliency.shape[0] == 1
        and saliency.shape[1:] == reference.shape
    ):
        return saliency[0]
    print(
        "Input gradient: FAIL shape mismatch: "
        f"{tuple(saliency.shape)} vs {tuple(reference.shape)}"
    )
    return None


def report_gradients(
    module, stream, normal, *, verbose=False, name_filter=None, kernel_filter=None,
    expected_disconnected=None
):
    """Report every selected gradient error and explicitly excluded names."""
    parameters = dict(module.named_parameters())
    names = []
    for name, parameter in parameters.items():
        if not parameter.requires_grad:
            print(f"{name}: SKIPPED (frozen)")
        elif name_filter is not None and not name_filter(name, parameter):
            print(f"{name}: SKIPPED (name filter)")
        else:
            names.append(name)
    rows = []
    complete = True
    for name in names:
        missing = [
            side
            for side, grads in (("streaming", stream), ("normal", normal))
            if name not in grads
        ]
        if len(missing) == 2 and expected_disconnected and expected_disconnected(name):
            print(f"{name}: SKIPPED (intentionally disconnected on both paths)")
            continue
        if missing:
            print(f"{name}: FAIL MISSING gradient ({', '.join(missing)})")
            complete = False
            continue
        a, b = stream[name], normal[name]
        if a.shape != b.shape or a.dtype != b.dtype or not (
            torch.isfinite(a).all() and torch.isfinite(b).all()
        ):
            print(f"{name}: FAIL INVALID gradient (shape/dtype mismatch or nonfinite)")
            complete = False
            continue
        diff = (a - b).abs()
        if not bool(torch.isfinite(diff).all()):
            print(f"{name}: FAIL nonfinite gradient difference")
            complete = False
            continue
        rows.append(
            (
                diff.max().item() if diff.numel() else 0.0,
                name,
                diff.mean().item() if diff.numel() else 0.0,
                a.abs().mean().item() if a.numel() else 0.0,
                b.abs().mean().item() if b.numel() else 0.0,
            )
        )
    status = "REVIEW (diagnostic only; no tolerance)" if complete else "FAIL"
    print(f"Parameter gradients: {status}; {len(rows)}/{len(names)} compared")
    for maximum, name, mean, a, b in sorted(rows, reverse=True):
        print(
            f"  {name}: stream mean abs={a:.6e}, normal mean abs={b:.6e}, "
            f"mean abs diff={mean:.6e}, max abs diff={maximum:.6e}"
        )
    if kernel_filter:
        kernel_rows = [
            row
            for row in rows
            if kernel_filter(row[1], dict(module.named_parameters())[row[1]])
        ]
        if kernel_rows:
            print(
                f"Spatial kernel gradients: {len(kernel_rows)} compared; max abs diff={max(row[0] for row in kernel_rows):.6e}"
            )

    return complete


def dummy_mask(size, device):
    """Build the spatial mask used by the masked model examples."""
    yy, xx = torch.meshgrid(
        torch.arange(size, device=device),
        torch.arange(size, device=device),
        indexing="ij",
    )
    return ((yy - size // 2).abs() + (xx - size // 2).abs()) <= max(8, size // 3)


def _report_tile_plan(engine, image, *, verbose):
    """Report the pending replay origins and nominal input-pixel step."""
    view = engine.inspect_image(tuple(image.shape))
    origins = engine.replay_origins
    if not origins:
        print("No pending replay origins")
        return
    plan = view.plan
    last_y, last_x, _ = origins[-1]
    shifted = (last_y != (plan.n_rows - 1) * view.step[0],
               last_x != (plan.n_cols - 1) * view.step[1])
    print(f"Safe tile step={view.step}, shifted boundary axes={shifted}")
    if verbose:
        print(f"Tile starts: {[(y, x) for y, x, _ in origins]}")


def run_comparison(
    engine,
    image,
    loss_fn,
    args,
    *,
    mask=None,
    name_filter=None,
    kernel_filter=None,
    coverage=None,
    expected_disconnected=None,
):
    """Compare streaming replay with an ordinary independently differentiated pass."""
    kwargs = {} if mask is None else {"mask": mask}
    model = engine.stream_module
    model.zero_grad(set_to_none=True)
    output, sf = measure(image.device, lambda: engine(image, **kwargs))
    _report_tile_plan(engine, image, verbose=args.verbose)
    outputs = (output,) if isinstance(output, torch.Tensor) else tuple(output)
    leaves = tuple(x.detach().requires_grad_() for x in outputs)
    upstream = torch.autograd.grad(loss_fn(leaves), leaves)
    replay_grad = upstream[0] if isinstance(output, torch.Tensor) else upstream
    _, sb = measure(image.device, lambda: engine.backward(image, replay_grad, **kwargs))
    stream_grads = snapshot(model)
    engine.disable()
    freeze_batchnorm(model)
    model.zero_grad(set_to_none=True)
    normal_image = image.detach().clone().requires_grad_(args.input_grad)
    normal_output, nf = measure(image.device, lambda: model(normal_image, **kwargs))
    normal_outputs = (
        (normal_output,)
        if isinstance(normal_output, torch.Tensor)
        else tuple(normal_output)
    )
    if len(outputs) != len(normal_outputs):
        raise RuntimeError("FAIL: Streaming and normal output counts differ")
    ok = True
    for index, (a, b) in enumerate(zip(outputs, normal_outputs)):
        ok = report_tensor(f"Output {index}", a, b) and ok
    normal_loss = loss_fn(normal_outputs)
    normal_upstream = torch.autograd.grad(
        normal_loss, normal_outputs, retain_graph=True
    )
    _, nb = measure(
        image.device, lambda: torch.autograd.backward(normal_outputs, normal_upstream)
    )
    normal_grads = snapshot(model)
    if args.input_grad:
        saliency = getattr(engine, "saliency_map", None)
        if missing_input_gradients(saliency, normal_image.grad):
            ok = False
        else:
            saliency = saliency.to(device=image.device, dtype=image.dtype)
            saliency = align_input_gradient(saliency, normal_image.grad)
            if saliency is None:
                ok = False
            else:
                ok = report_tensor("Input gradient", saliency, normal_image.grad) and ok
            if saliency is not None and coverage and args.diagnose_saliency_assembly:
                ok = coverage(
                    saliency,
                    normal_image.grad,
                    engine.saliency_coverage_map.to(image.device),
                    engine.saliency_nonzero_coverage_map.to(image.device),
                    rtol=args.input_grad_rtol,
                    atol=args.input_grad_atol,
                ) and ok
            if (
                saliency is not None
                and (
                    args.verbose
                    or args.verbose_saliency_coordinates
                    or args.diagnose_saliency_assembly
                )
            ):
                compare_saliency_candidates(
                    engine,
                    normal_image.grad,
                    rtol=args.input_grad_rtol,
                    atol=args.input_grad_atol,
                    verbose=args.verbose_saliency_coordinates,
                    diagnose_assembly=args.diagnose_saliency_assembly,
                )
    else:
        print("Input gradient: SKIPPED (--no-input-grad)")
    ok = report_gradients(
        model,
        stream_grads,
        normal_grads,
        verbose=args.verbose,
        name_filter=name_filter,
        kernel_filter=kernel_filter,
        expected_disconnected=expected_disconnected,
    ) and ok
    print(
        f"Backbone timings (seconds; loss derivative excluded): streaming forward={sf:.3f}, backward={sb:.3f}; normal forward={nf:.3f}, backward={nb:.3f}"
    )
    finish_comparison(ok)
