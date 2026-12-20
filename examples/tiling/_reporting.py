"""Summarize numerical parity and tile plans for the tiling examples."""

from dataclasses import dataclass
from math import inf

import torch
from lightstream.core.engine.output_helpers import _flatten_output_structure


@dataclass(frozen=True)
class TilePlan:
    """Input step bounds, grid shape, and ordered spatial replay windows."""

    forward_bound: tuple[int, int]
    backward_bound: tuple[int, int]
    alignment: tuple[int, int]
    step: tuple[int, int]
    grid: tuple[int, int]
    tile_height: int
    tile_width: int
    origins: tuple
    windows: tuple | None
    replayed: bool


@dataclass(frozen=True)
class Execution:
    """Detached results and diagnostics from one backend."""

    output: torch.Tensor | tuple | list | dict
    input_gradient: torch.Tensor | None
    parameter_gradients: dict[str, torch.Tensor | None]
    frozen_parameters: int
    plan: TilePlan | None = None
    issue: str | None = None


@dataclass(frozen=True)
class TensorDifference:
    """Elementwise error statistics for one output or gradient tensor."""

    name: str
    issue: str | None = None
    size: int = 0
    different: int = 0
    outside: int = 0
    mean_error: float = 0.0
    max_error: float = 0.0
    max_ratio: float = 0.0
    worst_flat_index: int | None = None


@dataclass(frozen=True)
class Comparison:
    """Numerical results for one directed backend comparison."""

    actual: str
    reference: str
    outputs: tuple[TensorDifference, ...]
    input_gradient: TensorDifference
    parameters: tuple[TensorDifference, ...]
    same_replay: bool | None
    execution_issues: tuple[str, ...]

    def failed(self, strict):
        """Return whether this comparison should fail the command."""
        fields = (*self.outputs, self.input_gradient, *self.parameters)
        return bool(self.execution_issues) or any(
            field.issue or (strict and field.outside) for field in fields
        )


def _tensor_difference(name, actual, reference, atol, rtol):
    """Measure errors against the reference's magnitude in bounded chunks."""
    if actual is None or reference is None:
        return TensorDifference(name, "missing tensor")
    if actual.shape != reference.shape:
        return TensorDifference(name, f"shape {tuple(actual.shape)} vs {tuple(reference.shape)}")
    if actual.dtype != reference.dtype:
        return TensorDifference(name, f"dtype {actual.dtype} vs {reference.dtype}")

    different = outside = 0
    error_sum = max_error = max_ratio = 0.0
    worst_ratio = -inf
    worst_flat_index = None
    chunk_size = 1_000_000
    chunks = zip(actual.reshape(-1).split(chunk_size), reference.reshape(-1).split(chunk_size))
    for chunk, (values, expected) in enumerate(chunks):
        if not values.numel():
            continue
        if not (torch.isfinite(values).all() and torch.isfinite(expected).all()):
            return TensorDifference(name, "nonfinite values")
        error = (values - expected).abs_()
        allowance = expected.abs().mul_(rtol).add_(atol)
        different += torch.count_nonzero(error).item()
        violations = error > allowance
        violations_count = torch.count_nonzero(violations).item()
        outside += violations_count
        error_sum += error.sum().item()
        max_error = max(max_error, error.max().item())
        # A zero allowance gives a ratio of zero for equality, infinity otherwise.
        ratio = (error / allowance).nan_to_num_(nan=0, posinf=inf)
        max_ratio = max(max_ratio, ratio.max().item())
        if violations_count:
            peak, position = ratio.masked_fill_(~violations, -inf).max(dim=0)
            if peak.item() > worst_ratio:
                worst_ratio = peak.item()
                worst_flat_index = chunk * chunk_size + position.item()
    size = actual.numel()
    return TensorDifference(name, size=size, different=different, outside=outside,
                            mean_error=error_sum / max(size, 1),
                            max_error=max_error, max_ratio=max_ratio,
                            worst_flat_index=worst_flat_index)


def compare_results(actual_name, reference_name, actual, reference, *, atol, rtol):
    """Measure outputs and trainable gradients for two executions.

    Parameters
    ----------
    actual_name, reference_name : str
        Display labels. Relative error is scaled by the reference values.
    actual, reference : Execution
        Detached output and gradient snapshots on CPU.
    atol, rtol : float
        Absolute and relative tolerances in the per-element error allowance.

    Returns
    -------
    Comparison
        Errors and verdict inputs in output, input gradient, and parameter order.
    """
    same_replay = None
    if actual.plan and reference.plan and actual.plan.windows is not None and reference.plan.windows is not None:
        same_replay = (actual.plan.origins == reference.plan.origins
                       and actual.plan.windows == reference.plan.windows)
    names = actual.parameter_gradients.keys() | reference.parameter_gradients.keys()
    values, actual_spec, paths = _flatten_output_structure(actual.output, include_paths=True)
    expected, reference_spec = _flatten_output_structure(reference.output)
    if actual_spec == reference_spec:
        outputs = tuple(_tensor_difference(path, value, target, atol, rtol)
                        for path, value, target in zip(paths, values, expected))
    else:
        outputs = (TensorDifference("output", "different output structures"),)
    return Comparison(
        actual_name, reference_name,
        outputs,
        _tensor_difference("input gradient", actual.input_gradient, reference.input_gradient, atol, rtol),
        tuple(_tensor_difference(name, actual.parameter_gradients.get(name),
                                 reference.parameter_gradients.get(name), atol, rtol)
              for name in sorted(names)),
        same_replay,
        tuple(f"{name}: {result.issue}" for name, result in
              ((actual_name, actual), (reference_name, reference)) if result.issue),
    )


def report_cache_geometry(caches, *, layer_order, per_layer):
    """Print available cache fields in legacy and analytical order."""
    print("\nCache geometry (" + " | ".join(caches) + ")")
    for field in ("tile_output_lost", "tile_gradient_lost", "required_input_alignment"):
        print(f"  {field}: " + " | ".join(str(cache.get(field)) for cache in caches.values()))
    if "legacy" in caches:
        print("  Legacy tile_gradient_lost measures cumulative backward loss on the input tile.")
    analytical = caches.get("analytical", {})
    if "analytical_input_dependency_lost" in analytical:
        print("  Analytical tile_gradient_lost encodes the backward step bound in input pixels.")
        print(f"  analytical_input_dependency_lost: {analytical['analytical_input_dependency_lost']} "
              "(dependency envelope, diagnostic only)")
    for name in layer_order:
        losses = [cache["net_stats"].get(name, {}).get("backward_valid_lost") for cache in caches.values()]
        if all(loss is not None for loss in losses):
            print(f"  First layer with backward stats in each cache ({name or '<root>'}) "
                  "backward_valid_lost: " + " | ".join(map(str, losses)))
            break
    if per_layer:
        names = sorted({name for cache in caches.values() for name in cache["net_stats"]})
        print("  Per-layer cache fields")
        for name in names:
            for field in ("lost", "grad_lost", "backward_valid_lost"):
                values = [cache["net_stats"].get(name, {}).get(field) for cache in caches.values()]
                marker = "  DIFFERENT" if len(values) == 2 and values[0] != values[1] else ""
                print(f"    {name} {field}: " + " | ".join(map(str, values)) + marker)


def _report_step_calculation(plan, cache, cache_name):
    """Explain the applied step and show per-head coverage on shared plans."""
    if len(cache["tile_output_shapes"]) > 1:
        _report_shared_step_calculation(plan, cache)
        return
    head_shape = cache["tile_output_shapes"][0]
    head_stride = cache["output_stride_per_output"][0]
    forward_lost = cache["tile_output_lost_all"][0]
    backward_lost = cache["tile_gradient_lost"]
    if cache_name == "legacy":
        print(f"    tile_output_lost: {forward_lost} (legacy forward probe at the output)")
        print(f"    tile_gradient_lost: {backward_lost} "
              "(legacy backward probe at the original input, cumulative across layers)")
    else:
        print(f"    tile_output_lost: {forward_lost} (FX forward validity at the output)")
        print(f"    tile_gradient_lost: {backward_lost} (derived from the forward bound in input pixels)")
        forward_h, forward_w = plan.forward_bound
        print("    Analytical encoding: top and left = 0, "
              f"bottom = max(0, {plan.tile_height} − {forward_h}) = {int(backward_lost.bottom)}, "
              f"right = max(0, {plan.tile_width} − {forward_w}) = {int(backward_lost.right)}")
        if "analytical_input_dependency_lost" in cache:
            print(f"    analytical_input_dependency_lost: {cache['analytical_input_dependency_lost']} "
                  "(reverse FX dependency envelope, diagnostic only)")
    sides = ((forward_lost.top, forward_lost.bottom, backward_lost.top, backward_lost.bottom),
             (forward_lost.left, forward_lost.right, backward_lost.left, backward_lost.right))
    for axis, (label, tile, losses) in enumerate(zip(("H", "W"), (plan.tile_height, plan.tile_width), sides)):
        before, after, grad_before, grad_after = map(int, losses)
        stride = int(head_stride[-2 + axis])
        extent = int(head_shape[-2 + axis])
        forward = max(1, plan.forward_bound[axis])
        backward = plan.backward_bound[axis]
        global_backward = tile - grad_before - grad_after
        alignment = plan.alignment[axis]
        limit = min(forward, backward)
        print(f"    {label} forward bound from tile_output_lost: "
              f"({extent} − {before} − {after}) × {stride} = {forward}")
        print(f"    {label} global backward bound from tile_gradient_lost: "
              f"{tile} − {grad_before} − {grad_after} = {global_backward}")
        print(f"    {label} backward bound after per-layer constraints: {backward}")
        print(f"    {label} step: min({forward}, {backward}) = {limit}, "
              f"max({alignment}, floor({limit} / {alignment}) × {alignment}) "
              f"= {plan.step[axis]} input pixels")


def _report_shared_step_calculation(plan, cache):
    head_bounds = {}
    for metadata, shape, stride, lost in zip(
        cache["output_metadata"], cache["tile_output_shapes"],
        cache["output_stride_per_output"], cache["tile_output_lost_all"],
    ):
        height, width = map(int, shape[-2:])
        h, w = map(int, stride[-2:])
        path = metadata["path"]
        bounds = ((height - lost.top - lost.bottom) * h, (width - lost.left - lost.right) * w)
        head_bounds[path] = bounds
        print(f"    Head {path} tile {height}×{width} | stride {h}×{w} | tile_output_lost {lost} "
              f"| forward bound {bounds[0]}×{bounds[1]} input pixels")
    lost = cache["tile_gradient_lost"]
    source = "tightest FX forward head" if "analytical_input_dependency_lost" in cache else "legacy input probe"
    print(f"    tile_gradient_lost: {lost} ({source})")
    for axis, label in enumerate(("H", "W")):
        forward, backward = plan.forward_bound[axis], plan.backward_bound[axis]
        heads = ", ".join(path for path, bounds in head_bounds.items() if bounds[axis] == forward)
        alignment = plan.alignment[axis]
        print(f"    {label} tightest forward head(s) {heads}: {forward} | backward bound: {backward}")
        print(f"    {label} step: max({alignment}, floor(min({forward}, {backward}) / {alignment}) "
              f"× {alignment}) = {plan.step[axis]} input pixels")


def report_tile_plans(results, caches, *, verbose):
    """Display actual tile steps, their bounds, output shapes, and replay counts."""
    print("\nTile plans")
    for name, result in results.items():
        plan = result.plan
        outputs, _, paths = _flatten_output_structure(result.output, include_paths=True)
        for path, output in zip(paths, outputs):
            print(f"  {name} {path if path == 'output' else 'output ' + path} shape: {tuple(output.shape)}")
        if plan is None:
            continue
        step = "×".join(map(str, plan.step))
        grid = "×".join(map(str, plan.grid))
        replayed = len(plan.origins) if plan.replayed else "skipped"
        print(f"    Step {step} input pixels | {len(plan.origins)} forward tiles ({grid}) "
              f"| backward replay {replayed}")
        if name in caches:
            _report_step_calculation(plan, caches[name], name)
        if verbose:
            print(f"    Tile origins: {[(y, x) for y, x, _ in plan.origins]}")
        if result.issue:
            print(f"    {result.issue}")


def _status(fields):
    if any(field.issue for field in fields):
        return "error"
    if any(field.outside for field in fields):
        return "outside tolerance"
    if any(field.different for field in fields):
        return "within tolerance"
    return "exact" if fields else "n/a"


def _report_tensor(field):
    if field.issue:
        print(f"    {field.name}: {field.issue}")
        return
    print(f"    {field.name}: max abs {field.max_error:.6g}, mean abs {field.mean_error:.6g}, "
          f"{field.different:,}/{field.size:,} differ, {field.outside:,} outside tolerance, "
          f"max error/allowance {field.max_ratio:.6g}")


def report_parity(comparisons, results, *, atol, rtol, verbose, per_layer=False):
    """Print the applied tolerance and errors under each directed comparison."""
    print(f"\nFP64 parity (atol={atol:g}, rtol={rtol:g})")
    for item in comparisons:
        print(f"  {item.actual} vs {item.reference}")
        if results[item.actual].plan and results[item.reference].plan:
            replay = {True: "match", False: "differ", None: "unavailable"}[item.same_replay]
            print(f"    Ordered tile origins and output replay windows: {replay}")
        for field in item.outputs:
            _report_tensor(field)
        _report_tensor(item.input_gradient)
        parameters = item.parameters
        valid = [field for field in parameters if field.issue is None]
        frozen = results[item.reference].frozen_parameters
        outside = sum(field.outside for field in valid)
        size = sum(field.size for field in valid)
        print(f"    Parameter gradients: {len(valid)}/{len(parameters)} compared, "
              f"{frozen} reference tensors frozen, {outside:,}/{size:,} values outside tolerance")
        for field in parameters:
            if field.issue:
                _report_tensor(field)
        if per_layer:
            displayed = valid
        else:
            ranked = sorted(valid, key=lambda field: field.max_error, reverse=True)
            displayed = ranked[:10 if verbose else 1]
        for field in displayed:
            _report_tensor(field)
        worst = max(valid, key=lambda field: field.max_ratio, default=None)
        if worst is not None and worst.outside and worst not in displayed:
            _report_tensor(worst)


def report_summary(name, comparisons, results, *, strict):
    """Print final verdicts and return whether the command should succeed."""
    print(f"\nFinal summary | {name}")
    print(f"  {'Comparison':<34} {'Forward':<19} {'Input gradient':<19} Parameter gradients")
    for item in comparisons:
        forward = _status(item.outputs)
        input_grad = _status((item.input_gradient,))
        parameters = _status(item.parameters)
        print(f"  {item.actual + ' vs ' + item.reference:<34} {forward:<19} "
              f"{input_grad:<19} {parameters}")
    tiles = [f"{label} {len(result.plan.origins)}" for label, result in results.items()
             if result.plan and label != "legacy repeat"]
    if tiles:
        print("  Forward tiles: " + " | ".join(tiles))
    for issue in dict.fromkeys(issue for item in comparisons for issue in item.execution_issues):
        print(f"  Execution error: {issue}")
    failed = any(item.failed(strict and item.actual != "legacy repeat") for item in comparisons)
    outside = any(_status(fields) == "outside tolerance" for item in comparisons
                  for fields in (item.outputs, (item.input_gradient,), item.parameters))
    verdict = "passed"
    if failed:
        verdict = "failed"
    elif outside:
        verdict = "completed with differences outside tolerance"
    print(f"  Result: {verdict} ({'strict' if strict else 'report mode'})")
    return not failed
