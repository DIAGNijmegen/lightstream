"""Optional spatial diagnostics for a single convolution weight gradient."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from torch import nn

from lightstream.core.layers.conv import StreamingConv2d


@dataclass(frozen=True)
class WeightProbe:
    """Identify a coefficient for a spatial convolution trace.

    Attributes
    ----------
    layer : str
        Module path relative to the model. An empty path selects the root.
    index : tuple of int
        Output channel, input channel within its group, kernel row, and kernel column.
    seam_radius : int
        Width of the inspected band on either side of an edge, in layer pixels.
    """

    layer: str
    index: tuple[int, int, int, int]
    seam_radius: int = 2


@dataclass(frozen=True)
class _Contribution:
    y: int
    x: int
    samples: np.ndarray
    gradient: np.ndarray
    in_bounds: np.ndarray

    @property
    def window(self):
        height, width = self.gradient.shape
        return np.s_[self.y:self.y + height, self.x:self.x + width]


@dataclass(frozen=True)
class WeightTrace:
    """Captured local gradients and their full-image grid."""

    calls: list[_Contribution]
    recorded: float | None = None
    stride: tuple[int, int] = (1, 1)


def add_weight_probe_argument(parser):
    """Add the optional convolution coefficient selector to a model CLI."""
    parser.add_argument("--trace-weight", nargs="?", const="auto", metavar="auto|LAYER:OUT,IN,ROW,COL",
                        help="trace the worst failing supported weight or specify a coefficient")


def parse_weight_probe(parser, text):
    """Parse an explicit coefficient or pass through automatic selection."""
    if text is None or text == "auto":
        return text
    layer, separator, indices = text.rpartition(":")
    try:
        index = tuple(int(value) for value in indices.split(","))
    except ValueError:
        parser.error("--trace-weight expects LAYER:OUT,IN,ROW,COL with integer indices")
    if not separator or len(index) != 4 or any(value < 0 for value in index):
        parser.error("--trace-weight expects LAYER:OUT,IN,ROW,COL with four nonnegative indices")
    return WeightProbe(layer, index)


def validate_weight_probe(model, probe):
    """Look up a convolution and validate the probe's layer and weight index."""
    try:
        conv = model.get_submodule(probe.layer)
    except AttributeError as exc:
        raise ValueError(f"{probe.layer}: weight probe layer was not found") from exc
    if not isinstance(conv, (nn.Conv2d, StreamingConv2d)):
        raise ValueError(f"{probe.layer}: weight probe requires Conv2d")
    if (conv.stride != (1, 1) or conv.padding_mode != "zeros"
            or isinstance(conv.padding, str)
            or any(2 * pad != dil * (size - 1) for pad, dil, size in
                   zip(conv.padding, conv.dilation, conv.kernel_size))):
        raise ValueError(f"{probe.layer}: weight probe requires a stride-one convolution "
                         "with numeric zero padding and matching input and output spatial shapes")
    if len(probe.index) != 4 or any(not 0 <= i < size for i, size in zip(probe.index, conv.weight.shape)):
        raise ValueError(f"{probe.layer}: invalid weight index {probe.index}")
    if not conv.weight.requires_grad:
        raise ValueError(f"{probe.layer}: traced weight must require a gradient")
    return conv


def _activation_channel(conv, out_channel, group_input_channel):
    """Convert a grouped weight's input index into a feature channel index."""
    group = out_channel // (conv.out_channels // conv.groups)
    return group * conv.weight.shape[1] + group_input_channel


def select_weight_probe(model, comparisons, results):
    """Return the largest tolerance violation supported by the weight probe.

    Parameters
    ----------
    model : torch.nn.Module
        Untiled model, used to validate candidate convolution coefficients.
    comparisons : iterable of Comparison
        Requested comparisons in report order.
    results : dict of str to Execution
        Original execution results used to resolve the coefficient indices.

    Returns
    -------
    tuple of (WeightProbe, Comparison, TensorDifference) or None
        Highest ranked traceable coefficient, its comparison and error.
        No result is returned if every traceable weight is within tolerance.
    """
    candidates = []
    for comparison in comparisons:
        for field in comparison.parameters:
            is_weight = field.name == "weight" or field.name.endswith(".weight")
            if is_weight and field.outside and field.worst_flat_index is not None:
                candidates.append((comparison, field))
    candidates.sort(key=lambda candidate: candidate[1].max_ratio, reverse=True)

    for comparison, field in candidates:
        layer = field.name.rpartition(".")[0]
        weight_shape = results[comparison.actual].parameter_gradients[field.name].shape
        if len(weight_shape) != 4:
            continue
        index = tuple(map(int, np.unravel_index(field.worst_flat_index, weight_shape)))
        probe = WeightProbe(layer, index)
        try:
            validate_weight_probe(model, probe)
        except ValueError:
            continue
        return probe, comparison, field
    return None


@contextmanager
def capture_weight_gradient(model, probe, *, tiled=False):
    """Capture the two operands of one convolution weight gradient.

    Parameters
    ----------
    model : torch.nn.Module
        Untiled model or converted streaming module.
    probe : WeightProbe
        Layer path and coefficient. The layer must use numeric zero padding,
        stride one, and preserve the spatial shape.
    tiled : bool, optional
        Read replay origins and the layer stride from the streaming convolution.

    Yields
    ------
    WeightTrace
        CPU snapshots for a batch of one. Forward hooks are removed on exit.
    """
    conv = validate_weight_probe(model, probe)
    if tiled and not isinstance(conv, StreamingConv2d):
        raise ValueError(f"{probe.layer}: tiled weight probe requires a converted streaming convolution")
    out_channel, group_input_channel, ky, kx = probe.index
    in_channel = _activation_channel(conv, out_channel, group_input_channel)
    shift_y = ky * conv.dilation[0] - conv.padding[0]
    shift_x = kx * conv.dilation[1] - conv.padding[1]
    stride = tuple(map(int, conv.output_stride[-2:])) if tiled else (1, 1)
    trace = WeightTrace([], stride=stride)

    def capture_forward(module, args, output):
        if args[0].shape[0] != 1:
            raise ValueError("the weight probe requires a batch of one")
        y = int(module.input_loc.y) if tiled else 0
        x = int(module.input_loc.x) if tiled else 0
        if y % stride[0] or x % stride[1]:
            raise ValueError(f"{probe.layer}: tile origin {(y, x)} is off the layer grid {stride}")
        activation = args[0][0, in_channel].detach().to(device="cpu", copy=True).numpy()

        def capture_backward(grad):
            gradient = grad[0, out_channel].detach().to(device="cpu", copy=True).numpy()
            height, width = gradient.shape
            top, bottom = max(0, -shift_y), max(0, min(height, height - shift_y))
            left, right = max(0, -shift_x), max(0, min(width, width - shift_x))
            in_bounds = np.zeros(gradient.shape, dtype=bool)
            samples = np.zeros_like(gradient)
            if top < bottom and left < right:
                region = np.s_[top:bottom, left:right]
                in_bounds[region] = True
                samples[region] = activation[top + shift_y:bottom + shift_y,
                                             left + shift_x:right + shift_x]
            trace.calls.append(_Contribution(y // stride[0], x // stride[1], samples,
                                             gradient, in_bounds))

        output.register_hook(capture_backward)

    handle = conv.register_forward_hook(capture_forward)
    try:
        yield trace
    finally:
        handle.remove()


def _report_replay_operands(trace, reference, seams):
    """Report operands where only one tile supplies a nonzero gradient."""
    counts = np.zeros(reference.gradient.shape, dtype=np.int32)
    for call in trace.calls:
        counts[call.window] += call.gradient != 0

    selected = np.zeros(counts.shape, dtype=bool)
    activation_error = np.zeros_like(reference.samples)
    gradient_error = np.zeros_like(reference.gradient)
    for call in trace.calls:
        window = call.window
        only_here = ((counts[window] == 1) & (call.gradient != 0)
                     & call.in_bounds & reference.in_bounds[window])
        selected[window] |= only_here
        activation_error[window][only_here] = np.abs(
            call.samples[only_here] - reference.samples[window][only_here]
        )
        gradient_error[window][only_here] = np.abs(
            call.gradient[only_here] - reference.gradient[window][only_here]
        )
    for label, region in (("all", selected), ("away from edges", selected & ~seams)):
        size = np.count_nonzero(region)
        print(f"    Single replay, in-bounds sample ({label}): {size:,} positions")
        if size:
            for name, error in (("activation", activation_error), ("output gradient", gradient_error)):
                values = error[region]
                print(f"      {name}: {np.count_nonzero(values):,}/{size:,} differ, "
                      f"max abs {values.max():.6g}")


def _seam_mask(shape, trace, plan, radius):
    rows, cols = set(), set()
    spatial = plan.windows
    if spatial is None:
        raise ValueError("the weight probe requires a spatial output to locate seams")
    # Each window carries both its head-grid bounds and its stride in input pixels.
    for (y, x, _), (top, left, bottom, right, head_h, head_w) in zip(plan.origins, spatial):
        rows.update((y, y + plan.tile_height, top * head_h, bottom * head_h))
        cols.update((x, x + plan.tile_width, left * head_w, right * head_w))
    mask = np.zeros(shape, dtype=bool)
    for row in rows:
        row //= trace.stride[0]
        if 0 < row < shape[0]:
            mask[max(0, row - radius):row + radius, :] = True
    for col in cols:
        col //= trace.stride[1]
        if 0 < col < shape[1]:
            mask[:, max(0, col - radius):col + radius] = True
    return mask


def _spatial_sum(trace, shape):
    spatial = np.zeros(shape, dtype=np.float64)

    def terms():
        for call in trace.calls:
            products = call.samples * call.gradient
            region = spatial[call.window]
            if region.shape != products.shape:
                raise ValueError("a weight trace replay falls outside the untiled layer grid")
            region += products
            yield from products.flat

    return spatial, math.fsum(terms())


def _trace_available(trace):
    return (trace.recorded is not None and math.isfinite(trace.recorded)
            and all(np.isfinite(call.samples).all() and np.isfinite(call.gradient).all()
                    for call in trace.calls))


def report_weight_traces(probe, traces, plans):
    """Compare captured products and final reductions with an untiled trace.

    Parameters
    ----------
    probe : WeightProbe
        Location and seam band used in the report.
    traces : dict of str to WeightTrace
        Completed snapshots including exactly one untiled call, and one call
        per replay tile for each selected tiled backend.
    plans : dict of str to TilePlan
        The matching tiled plans and output replay windows.
    """
    if "untiled" not in traces:
        print("\nWeight trace skipped: untiled backward unavailable")
        return
    reference = traces["untiled"]
    if len(reference.calls) != 1:
        raise ValueError(f"{probe.layer}: expected the untiled convolution to run once")
    if not _trace_available(reference):
        print("\nWeight trace skipped: untiled operand or gradient is missing or nonfinite")
        return
    shape = reference.calls[0].gradient.shape
    spatial_reference, reference_total = _spatial_sum(reference, shape)
    print(f"\nWeight trace | {probe.layer}.weight{probe.index}")
    for name, trace in traces.items():
        if not _trace_available(trace):
            print(f"  {name}: trace unavailable because an operand or gradient is missing or nonfinite")
            continue
        if name == "untiled":
            total = reference_total
        else:
            plan = plans[name]
            if len(trace.calls) != len(plan.origins):
                raise ValueError(f"{name} {probe.layer}: expected one call per replay tile")
            spatial, total = _spatial_sum(trace, shape)
        print(f"  {name} ({len(trace.calls)} calls): CPU sum {total:.17g}, "
              f"autograd {trace.recorded:.17g}, reduction delta {trace.recorded - total:+.6g}")
        if name == "untiled":
            continue
        print(f"    Tiled minus untiled: CPU sums {total - reference_total:+.6g}, "
              f"autograd {trace.recorded - reference.recorded:+.6g}")
        seams = _seam_mask(shape, trace, plan, probe.seam_radius)
        deltas = np.abs(spatial - spatial_reference)
        peak = np.unravel_index(deltas.argmax(), deltas.shape)
        print(f"    Spatial max abs {deltas[peak]:.6g} at layer row {peak[0]}, col {peak[1]}")
        for region, selected in (("near tile or output crop edges", seams), ("away from edges", ~seams)):
            values = deltas[selected]
            if values.size:
                print(f"    {region}: {np.count_nonzero(values):,}/{values.size:,} differ, "
                      f"mean abs {values.mean():.6g}, max abs {values.max():.6g}")
        if not np.any(deltas):
            print("    Spatial contribution maps match exactly.")
            if total == reference_total and trace.recorded != reference.recorded:
                print("    CPU sums match. The difference appears in autograd's reduction.")
        elif not np.any(deltas[~seams]):
            print(f"    Spatial differences are confined to the {probe.seam_radius}-pixel edge bands.")
        else:
            print("    Spatial differences extend outside the edge bands.")
        _report_replay_operands(trace, reference.calls[0], seams)
