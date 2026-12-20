"""Run selected FP64 comparisons with shared inputs, weights, and upstream data."""

import argparse
import copy
import math
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import torch

from lightstream.core.analytical_geometry import graph_cache, trace_geometry
from lightstream.core.constructor import StreamingConstructor

if __package__:
    from ._measurement import measure
    from ._probes import (capture_weight_gradient, report_weight_traces, select_weight_probe,
                          validate_weight_probe)
    from ._reporting import (Execution, TilePlan, compare_results, report_cache_geometry,
                             report_parity, report_summary, report_tile_plans)
else:
    from _measurement import measure
    from _probes import (capture_weight_gradient, report_weight_traces, select_weight_probe,
                         validate_weight_probe)
    from _reporting import (Execution, TilePlan, compare_results, report_cache_geometry,
                            report_parity, report_summary, report_tile_plans)


COMPARISONS = {
    "legacy-vs-untiled": ("legacy", "untiled"),
    "analytical-vs-untiled": ("analytical", "untiled"),
    "analytical-vs-legacy": ("analytical", "legacy"),
}
BASELINE_ATOL = 1e-11
BASELINE_RTOL = 1e-10


def add_comparison_arguments(parser):
    """Register the shared comparison switches on an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser that owns the model-specific options.
    """
    parser.add_argument("--compare", action="append", choices=COMPARISONS,
                        help="select a comparison, repeat to select more (default: all three)")
    parser.add_argument("--atol", type=float, default=BASELINE_ATOL,
                        help="absolute FP64 tolerance (default: %(default)s)")
    parser.add_argument("--rtol", type=float, default=BASELINE_RTOL,
                        help="relative FP64 tolerance (default: %(default)s)")
    parser.add_argument("--strict", action="store_true",
                        help="fail if a selected comparison exceeds tolerance")
    parser.add_argument("--verbose", action="store_true",
                        help="include per-layer cache fields, tile origins, and more parameter errors")
    parser.add_argument("--legacy-cache-progress", action=argparse.BooleanOptionalAction, default=True,
                        help="show legacy cache preparation and probe progress (default: enabled)")
    parser.add_argument("--per-layer", action="store_true",
                        help="include per-layer cache fields and every named parameter gradient")
    parser.add_argument("--repeat-legacy", action="store_true",
                        help="repeat the selected legacy execution and report its reproducibility")


def _validate_options(comparisons, atol, rtol, repeat_legacy, weight_probe):
    if not comparisons or any(name not in COMPARISONS for name in comparisons):
        raise ValueError(f"select at least one of {', '.join(COMPARISONS)}")
    if any(not math.isfinite(value) or value < 0 for value in (atol, rtol)):
        raise ValueError("--atol and --rtol must be finite and nonnegative")
    backends = {backend for name in comparisons for backend in COMPARISONS[name]}
    if repeat_legacy and "legacy" not in backends:
        raise ValueError("--repeat-legacy requires a comparison involving legacy")
    if weight_probe and "untiled" not in backends:
        raise ValueError("--trace-weight requires a comparison involving untiled")
    return backends


def comparison_options(parser, args, *, weight_probe=None):
    """Translate parsed switches into validated runner options.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser used to display a usage error for incompatible options.
    args : argparse.Namespace
        Arguments parsed after registering the shared comparison switches.
    weight_probe : WeightProbe, {"auto"}, or None, optional
        Coefficient selection or automatic selection after the parity check.

    Returns
    -------
    dict
        Keyword arguments for run_comparisons.
    """
    options = dict(
        comparisons=args.compare if args.compare is not None else tuple(COMPARISONS),
        atol=args.atol, rtol=args.rtol, strict=args.strict, verbose=args.verbose, per_layer=args.per_layer,
        legacy_cache_progress=args.legacy_cache_progress, repeat_legacy=args.repeat_legacy,
        weight_probe=weight_probe,
    )
    try:
        _validate_options(options["comparisons"], args.atol, args.rtol,
                          args.repeat_legacy, weight_probe)
    except ValueError as exc:
        parser.error(str(exc))
    return options


@contextmanager
def _measure_execution(label, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    with measure(f"  {label}"):
        yield
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def _prepare_engines(model, tile_size, backends, keep_modules, channels, *, legacy_cache_progress):
    engines, caches = {}, {}
    options = dict(tile_size=tile_size, statistics_on_cpu=True, copy_to_gpu=False,
                   normalize_on_gpu=False, add_keep_modules=list(keep_modules))
    analytical = None
    if "analytical" in backends:
        with measure("  FX trace and standalone forward/backward cache generation"):
            analytical = graph_cache(trace_geometry(model), tile_size, tile_size, channels,
                                     report=lambda line: print(f"  {line}"))
    if "legacy" in backends:
        with measure("  Legacy preparation and cache export"):
            legacy = StreamingConstructor(
                copy.deepcopy(model), verbose=legacy_cache_progress, **options
            ).prepare_streaming_model()
            engines["legacy"] = legacy
            caches["legacy"] = legacy.get_tile_cache()
    if analytical is not None:
        with measure("  Analytical cache installation"):
            engines["analytical"] = StreamingConstructor(
                copy.deepcopy(model), tile_cache=analytical, cache_only=True, verbose=False, **options
            ).prepare_streaming_model()
        caches["analytical"] = analytical
    return engines, caches


def _get_tile_plan(engine, output):
    state = engine._forward_state
    plan = state.plan
    origins = tuple(state.tiles)
    stride = engine.geometry.output_stride_per_output[0]
    stride_h, stride_w = map(int, stride[-2:])
    valid_heights, valid_widths = engine._compute_valid_output_sizes()
    windows = None
    if output.ndim == 4 and not state.reducer_head_map:
        windows = []
        shape = engine.geometry.tile_output_shapes[0]
        lost = engine.geometry.tile_output_lost_all[0]
        for y, x, sides in origins:
            row, col = plan.head_output_window(y, x, stride, shape, sides, output.shape)
            crop = engine._get_tile_lost_for_sides(sides, lost)
            windows.append((row + int(crop.top), col + int(crop.left),
                            row + int(shape[-2]) - int(crop.bottom),
                            col + int(shape[-1]) - int(crop.right), stride_h, stride_w))
    return TilePlan(
        forward_bound=(valid_heights[0] * stride_h, valid_widths[0] * stride_w),
        backward_bound=tuple(map(int, engine._compute_internal_safe_input_step())),
        alignment=(math.lcm(stride_h, plan.alignment[0]), math.lcm(stride_w, plan.alignment[1])),
        step=(plan.valid_input_height, plan.valid_input_width),
        grid=(plan.n_rows, plan.n_cols), tile_height=plan.tile_height, tile_width=plan.tile_width,
        origins=origins, windows=tuple(windows) if windows is not None else None, replayed=False,
    )


def _require_tensor(output):
    if not isinstance(output, torch.Tensor):
        raise ValueError("the tiling comparison runner currently requires a single tensor output")
    return output


def _create_upstream(output, make_upstream):
    upstream = make_upstream(output.detach())
    if not isinstance(upstream, torch.Tensor) or upstream.shape != output.shape:
        raise ValueError("make_upstream must return a tensor with the same shape as the output")
    return upstream.detach().to(output)


def _snapshot(output, input_tensor, model, plan=None, issue=None):
    # Keep snapshots on CPU so each GPU execution can release its tensors.
    parameters = dict(model.named_parameters())
    parameter_gradients = {
        name: param.grad.detach().cpu() if param.grad is not None else None
        for name, param in parameters.items() if param.requires_grad
    }
    return Execution(output.detach().cpu(),
                     input_tensor.grad.detach().cpu() if input_tensor.grad is not None else None,
                     parameter_gradients, sum(not param.requires_grad for param in parameters.values()),
                     plan, issue)


def _record_trace(trace, probe, result):
    if trace is None:
        return None
    param_name = f"{probe.layer}.weight" if probe.layer else "weight"
    gradient = result.parameter_gradients.get(param_name)
    return replace(trace, recorded=gradient[probe.index].item() if gradient is not None else None)


def _run_untiled(model, image, make_upstream, probe):
    model = copy.deepcopy(model).to(image.device)
    model.zero_grad(set_to_none=True)
    input_tensor = image.detach().clone().requires_grad_()
    capture = capture_weight_gradient(model, probe) if probe else nullcontext()
    with capture as trace, _measure_execution("Untiled FP64 forward and backward", image.device):
        output = _require_tensor(model(input_tensor))
        upstream = _create_upstream(output, make_upstream)
        output.backward(upstream)
    result = _snapshot(output, input_tensor, model)
    return result, upstream, _record_trace(trace, probe, result)


def _run_tiled(label, engine, image, upstream, make_upstream, probe):
    engine.to(image.device).eval()
    # The streaming engine also has a device field used for tile transfers.
    engine.device = image.device
    engine.zero_grad(set_to_none=True)
    input_tensor = image.detach().clone().requires_grad_()
    with _measure_execution(f"{label} tiled FP64 forward", image.device):
        output = _require_tensor(engine(input_tensor))
    plan = _get_tile_plan(engine, output)
    trace = None
    issues = []
    if len({(y, x) for y, x, _ in plan.origins}) < 2:
        issues.append("the run did not cover multiple distinct tile origins")
    if upstream is None:
        upstream = _create_upstream(output, make_upstream)
    if output.shape != upstream.shape:
        issues.append(f"backward skipped for output shape {tuple(output.shape)} "
                      f"and shared upstream shape {tuple(upstream.shape)}")
    else:
        capture = capture_weight_gradient(engine.stream_module, probe, tiled=True) if probe else nullcontext()
        with capture as trace, _measure_execution(f"{label} tiled FP64 backward", image.device):
            engine.backward(input_tensor, upstream)
        plan = replace(plan, replayed=True)
    result = _snapshot(output, input_tensor, engine.stream_module, plan, ". ".join(issues) or None)
    return result, upstream, _record_trace(trace, probe, result)


def _trace_worst_weight(model, image, upstream, engines, checks, results):
    """Rerun the comparison with the worst traceable weight and log its trace."""
    selection = select_weight_probe(model, checks, results)
    if selection is None:
        print("\nAutomatic weight trace skipped. No traceable weight coefficient exceeded tolerance.")
        return
    probe, comparison, field = selection
    print(f"\nAutomatic weight trace | {field.name}{probe.index} | "
          f"{comparison.actual} vs {comparison.reference} | error/allowance {field.max_ratio:.6g}")
    print("  Replaying the affected paths with the original input, upstream gradient, and caches.")

    def reuse_upstream(_output):
        return upstream

    _, _, reference_trace = _run_untiled(model, image, reuse_upstream, probe)
    traces = {"untiled": reference_trace}
    plans = {}
    for label in (comparison.actual, comparison.reference):
        if label == "untiled":
            continue
        result, _, trace = _run_tiled(label, engines[label], image, upstream, reuse_upstream, probe)
        traces[label] = trace
        plans[label] = result.plan
        engines[label].zero_grad(set_to_none=True)
        engines[label].cpu()
        del result
    report_weight_traces(probe, traces, plans)


def run_comparisons(name, model, image, tile_size, *, comparisons=tuple(COMPARISONS),
                    atol=BASELINE_ATOL, rtol=BASELINE_RTOL, strict=False, verbose=False,
                    per_layer=False, keep_modules=(), legacy_cache_progress=True, repeat_legacy=False,
                    weight_probe=None, make_upstream=None):
    """Execute and report selected comparisons for one model.

    Parameters
    ----------
    name : str
        Model or case label for the report.
    model : torch.nn.Module
        Model with one tensor output. Copies run in FP64 eval mode. Configure
        parameter freezing on this model before calling.
    image : torch.Tensor
        FP64 NCHW input on the desired evaluation device. Cache setup uses CPU.
    tile_size : int
        Square tile size in input pixels.
    comparisons : iterable of str, optional
        Keys from COMPARISONS. Required executions are shared by all pairs.
    atol, rtol : float, optional
        Absolute and relative tolerances. The reference sets the relative scale.
    strict, verbose : bool, optional
        Fail on selected numerical mismatches, or print additional details.
    per_layer : bool, optional
        Print per-layer cache fields and all named parameter gradient differences.
    keep_modules : iterable of type, optional
        Module classes to pass through as kept modules during streaming setup.
    legacy_cache_progress : bool, optional
        Show the legacy constructor's cache preparation and probe messages.
        Enabled by default when legacy execution is selected.
    repeat_legacy : bool, optional
        Repeat the legacy execution with the original input and upstream tensor.
    weight_probe : WeightProbe, {"auto"}, or None, optional
        Capture one convolution coefficient against untiled. Automatic mode
        selects a failing coefficient and reruns the affected paths.
    make_upstream : callable or None, optional
        Map the first detached output to an upstream tensor of the same shape.
        For a loss-based check, enable gradients on a copy inside this callable.
        The resulting tensor is reused verbatim across the selected backends.
        The default samples a standard normal tensor from a local seed of 43.

    Returns
    -------
    bool
        Whether the command should succeed. Structural errors fail in both
        modes. Numerical differences outside tolerance fail in strict mode.
    """
    comparisons = tuple(dict.fromkeys(comparisons))
    backends = _validate_options(comparisons, atol, rtol, repeat_legacy, weight_probe)
    if image.ndim != 4 or image.dtype != torch.float64:
        raise ValueError("image must be an FP64 NCHW tensor")
    auto_trace = weight_probe == "auto"
    explicit_probe = None if auto_trace else weight_probe
    if weight_probe:
        if image.shape[0] != 1:
            raise ValueError("the weight probe requires a batch of one")
        if explicit_probe:
            validate_weight_probe(model, explicit_probe)
    upstream_description = "standard normal, seed 43"
    if make_upstream is None:
        generator = torch.Generator(device=image.device).manual_seed(43)

        def make_upstream(output):
            return torch.randn(output.shape, device=output.device, dtype=output.dtype, generator=generator)
    else:
        upstream_description = "custom callable"
    print(f"\nConfiguration | {name}")
    height, width = image.shape[-2:]
    print(f"  Evaluation: {image.device} FP64 | cache: CPU | image {height}×{width} | tile {tile_size}")
    print("  Checks: " + ", ".join(comparisons))
    print(f"  Upstream: {upstream_description}")

    print("\nCache setup")
    base_model = copy.deepcopy(model).cpu().eval().double()
    engines, caches = _prepare_engines(
        base_model, tile_size, backends, keep_modules, image.shape[1],
        legacy_cache_progress=legacy_cache_progress,
    )
    report_cache_geometry(caches, layer_order=(name for name, _ in base_model.named_modules()),
                          per_layer=verbose or per_layer)

    print("\nExecution")
    results, traces = {}, {}
    upstream = None
    if "untiled" in backends:
        results["untiled"], upstream, traces["untiled"] = _run_untiled(
            base_model, image, make_upstream, explicit_probe
        )
    if not auto_trace:
        del base_model
    for label in tuple(engines):
        engine = engines[label] if auto_trace else engines.pop(label)
        results[label], upstream, traces[label] = _run_tiled(
            label, engine, image, upstream, make_upstream, explicit_probe
        )
        if repeat_legacy and label == "legacy":
            results["legacy repeat"], _, _ = _run_tiled(
                "legacy repeat", engine, image, upstream, make_upstream, None
            )
        if auto_trace:
            engine.zero_grad(set_to_none=True)
            engine.cpu()
        del engine

    report_tile_plans(results, caches, verbose=verbose)
    pairs = [COMPARISONS[name] for name in comparisons]
    if repeat_legacy:
        pairs.append(("legacy repeat", "legacy"))
    checks = [
        compare_results(actual, reference, results[actual], results[reference], atol=atol, rtol=rtol)
        for actual, reference in pairs
    ]
    report_parity(checks, results, atol=atol, rtol=rtol, verbose=verbose, per_layer=per_layer)
    if auto_trace:
        _trace_worst_weight(base_model, image, upstream, engines, checks[:len(comparisons)], results)
    elif explicit_probe:
        report_weight_traces(explicit_probe, {name: trace for name, trace in traces.items() if trace},
                             {name: result.plan for name, result in results.items() if result.plan})
    return report_summary(name, checks, results, strict=strict)
