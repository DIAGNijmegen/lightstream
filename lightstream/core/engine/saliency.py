"""Capture model-input gradients during replay and assemble CPU maps.

Ownership applies to output queries. Two disjoint sets of queries can both
depend on the same input pixel. Autograd combines all paths inside one tile,
and the CPU map sums those contributions at the recorded input-pixel origin.
"""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import logging
from weakref import ref

import torch

from lightstream.core.geometry import Box, Lost, _new_value_indices, _triple
from lightstream.core.layers import StreamingConv2d


logger = logging.getLogger(__name__)


def _window(y, x, tensor):
    """Return half-open NCHW slices using the actual cropped extent in pixels."""
    return (..., slice(y, y + tensor.shape[-2]), slice(x, x + tensor.shape[-1]))


def _bounds(window):
    """Return top, left, bottom, right in image pixels."""
    rows, cols = window[-2:]
    return rows.start, cols.start, rows.stop, cols.stop


def _optional_map(shape, dtype, name):
    """Retain diagnostic metadata if an optional full-image map cannot fit."""
    try:
        return torch.zeros(shape, dtype=dtype, device="cpu")
    except (MemoryError, RuntimeError):
        logger.warning("Cannot allocate saliency diagnostic map %r; keeping metadata.", name)
        return None


@dataclass
class _Diagnostics:
    """Optional CPU buffers, separate from the additive production result."""

    maps: dict
    counts: dict
    records: list
    destinations: torch.Tensor

    def add(self, name, window, source):
        """Count nonzero contributions before cancellation in overlapping tiles."""
        candidate = self.maps.get(name)
        if candidate is not None:
            candidate[window] += source
        count = self.counts.get(name)
        if count is not None:
            count[window] += source.ne(0).to(count.dtype)

    def record(self, gradient, location, probe):
        """Compare full writes with historical trimming and first-claim crops.

        Candidate windows use convolution-output pixels until converted back
        with the layer stride. The raw origin is always in image pixels.
        """
        sides = location.sides
        y, x = int(location.y), int(location.x)
        raw_window = _window(y, x, gradient)
        self.add("raw", raw_window, gradient)
        self.add("production", raw_window, gradient)

        if probe is None or probe.output_shape is None:
            # No matching convolutional grid was observed. Raw writes still
            # have a known destination, but no hypothetical crop is implied.
            stride = output_stride = (1, 1, 1)
            grad_lost = Lost(0, 0, 0, 0)
            owned = Box(0, gradient.shape[-2], 0, gradient.shape[-1], sides)
            cursor = Box(y, y + owned.height, x + owned.width, 0, sides)
        else:
            layer = probe.layer
            stride = tuple(int(value) for value in _triple(layer.stride))
            output_stride = tuple(int(value) for value in layer.output_stride)
            grad_lost = layer.grad_lost

        lost = Lost(
            0 if sides.top else grad_lost.top,
            0 if sides.left else grad_lost.left,
            0 if sides.bottom else grad_lost.bottom,
            0 if sides.right else grad_lost.right,
        )
        dy, dx = stride[-2:]
        if probe is not None and probe.output_shape is not None:
            origin = Box(
                y // (output_stride[1] * dy) + lost.top, 0,
                x // (output_stride[2] * dx) + lost.left, 0, sides,
            )
            batch, channels, height, width = probe.output_shape
            shape = (batch, channels, height - lost.top - lost.bottom, width - lost.left - lost.right)
            owned, cursor = _new_value_indices(shape, origin, probe.previous)

        valid = gradient[
            ...,
            lost.top * dy:gradient.shape[-2] - lost.bottom * dy,
            lost.left * dx:gradient.shape[-1] - lost.right * dx,
        ]
        selected = valid[
            ...,
            owned.y * dy:(owned.y + owned.height) * dy,
            owned.x * dx:(owned.x + owned.width) * dx,
        ]
        valid_window = _window(y + lost.top * dy, x + lost.left * dx, valid)
        # A partial stride at the last edge has fewer pixels than a full cell.
        target = _window(
            y + (lost.top + owned.y) * dy,
            x + (lost.left + owned.x) * dx,
            selected,
        )
        rows, cols = target[-2:]
        visible = self.destinations[rows, cols]
        overlaps = bool(visible.any())
        visible.fill_(True)
        self.add("grad_lost", valid_window, valid)
        self.add("ownership", target, selected)
        self.records.append({
            "input_loc": {"y": y, "x": x},
            "sides": dict(sides._asdict()),
            "stride": stride,
            "output_stride": output_stride,
            "grad_lost": {side: int(getattr(grad_lost, side)) for side in sides._fields},
            "raw_shape": tuple(gradient.shape),
            "post_grad_lost_shape": tuple(valid.shape),
            "post_ownership_shape": tuple(selected.shape),
            "raw_nonzero": int(gradient.count_nonzero()),
            "post_grad_lost_nonzero": int(valid.count_nonzero()),
            "post_ownership_nonzero": int(selected.count_nonzero()),
            "new_output_box": _box_fields(owned),
            "updated_total_indices": _box_fields(cursor),
            "destination_slices": (rows.start, rows.stop, cols.start, cols.stop),
            "candidate_destination_slices": {
                "raw": _bounds(raw_window),
                "grad_lost": _bounds(valid_window),
                "ownership": _bounds(target),
            },
            "destination_overlaps_previous": overlaps,
        })


def _box_fields(box):
    """Snapshot the diagnostic cursor as scalars suitable for JSON reports."""
    return {key: int(getattr(box, key)) for key in ("y", "x", "height", "width")}


@dataclass
class _ConvProbe:
    """Keep only the cursor before autograd and the observed output extent."""

    layer: StreamingConv2d
    previous: Box
    input_shape: tuple
    output_shape: tuple | None = None

    def observe(self, grad_in, grad_out):
        if grad_in[0] is not None and tuple(grad_in[0].shape) == self.input_shape and grad_out[0] is not None:
            self.output_shape = tuple(grad_out[0].shape)


@dataclass
class InputSaliency:
    """CPU accumulator for one NCHW image, with optional per-element evidence."""

    values: torch.Tensor
    coverage: torch.Tensor | None = None
    nonzero: torch.Tensor | None = None
    diagnostics: _Diagnostics | None = None
    probe: _ConvProbe | None = None

    def add(self, location, gradient):
        """Add a complete halo at its input origin without scaling by output stride."""
        source = gradient.detach().cpu()
        destination = _window(int(location.y), int(location.x), source)
        self.values[destination] += source
        if self.coverage is not None:
            self.coverage[destination] = True
            self.nonzero[destination] |= source.ne(0)
        if self.diagnostics is not None:
            self.diagnostics.record(source, location, self.probe)


@contextmanager
def capture_input_gradient(capture, tile, location, observer):
    """Observe exactly one normalized model input through its matching VJP.

    A fresh view tracks a caller's existing input graph without reading its
    accumulated leaf gradient. For ordinary inputs a detached tile leaf owns
    the temporary flag. Each invocation has an independent gradient buffer.
    """
    if capture is None:
        yield tile
        return

    # Legacy location consumers share a mutable Box. Keep this origin stable
    # through autograd even if a layer moves its cursor in the meantime.
    location = copy(location)
    if tile.requires_grad:
        tile = tile.view_as(tile)
        tile.retain_grad()
    else:
        tile = tile.detach().requires_grad_(True)
    if capture.diagnostics is not None and observer is not None:
        capture.probe = _ConvProbe(observer, copy(observer.seen_indices), tuple(tile.shape))
    try:
        yield tile
        if tile.grad is not None:
            capture.add(location, tile.grad)
    finally:
        capture.probe = None


_MAP_FIELDS = (
    "saliency_map", "saliency_coverage_map", "saliency_nonzero_coverage_map",
    "saliency_diagnostic_records", "_saliency_diagnostic_destination_coverage",
    "saliency_diagnostic_maps", "saliency_diagnostic_write_count_maps",
    "saliency_diagnostic_count_maps", "saliency_old_indices", "_input_saliency",
)


def clear_input_saliency(engine):
    """Drop the preceding slide's public maps and private scratch references."""
    for name in _MAP_FIELDS:
        engine.__dict__.pop(name, None)


def initialize_input_saliency(engine, image):
    """Open one fresh CPU accumulator and publish the established diagnostic views."""
    clear_input_saliency(engine)
    if not engine.gather_input_gradient or torch.is_inference_mode_enabled():
        return

    state = engine._forward_state

    def discard_failed_capture(error_type, error, traceback):
        if error is not None or not state.replay_index:
            clear_input_saliency(engine)

    state.cleanup.push(discard_failed_capture)
    capture = InputSaliency(torch.zeros(image.shape, dtype=engine.dtype, device="cpu"))
    engine._input_saliency = capture
    engine.saliency_map = capture.values
    if not engine.diagnose_saliency_assembly:
        return

    capture.coverage = engine.saliency_coverage_map = torch.zeros(
        image.shape, dtype=torch.bool, device="cpu"
    )
    capture.nonzero = engine.saliency_nonzero_coverage_map = torch.zeros_like(capture.coverage)
    names = ("raw", "grad_lost", "ownership")
    maps = {key: _optional_map(image.shape, engine.dtype, key) for key in (*names, "production")}
    counts = {key: _optional_map(image.shape, torch.int32, key) for key in names}
    destinations = torch.zeros(image.shape[-2:], dtype=torch.bool, device="cpu")
    capture.diagnostics = _Diagnostics(maps, counts, [], destinations)
    engine.saliency_diagnostic_records = capture.diagnostics.records
    engine._saliency_diagnostic_destination_coverage = destinations
    engine.saliency_diagnostic_maps = maps
    engine.saliency_diagnostic_write_count_maps = engine.saliency_diagnostic_count_maps = counts


@dataclass
class _Registration:
    """Pair a removable module observer with its original hook-kind marker."""

    module: ref
    handle: object
    previous_mode: bool | None

    def remove(self):
        """Remove only our observer, respecting other users' backward hooks."""
        self.handle.remove()
        module = self.module()
        if module is not None and not module._backward_hooks:
            module._is_full_backward_hook = self.previous_mode


def register_input_saliency_hook(engine):
    """Own one optional convolution observer for the installed model.

    The observer retains only shapes for the historical crop diagnostics.
    Input gradients come from the tile so branches bypassing this layer also
    contribute and the first convolution can have any channel count.
    """
    current = getattr(engine, "_saliency_registration", None)
    if current is not None and current in engine._hooks:
        current.remove()
        engine._hooks.remove(current)
    engine._saliency_registration = None
    engine.saliency_input_module = None
    if not engine.gather_input_gradient:
        clear_input_saliency(engine)
        return
    owner = ref(engine)

    def observe(layer, grad_in, grad_out):
        target = owner()
        capture = getattr(target, "_input_saliency", None)
        if capture is not None and capture.probe is not None and capture.probe.layer is layer:
            capture.probe.observe(grad_in, grad_out)

    for layer in engine.stream_module.modules():
        if isinstance(layer, StreamingConv2d) and layer.in_channels == 3:
            mode = layer._is_full_backward_hook
            try:
                handle = layer.register_full_backward_hook(observe)
            except BaseException:
                # Registration can fail after selecting the hook kind. Keep
                # caller-owned callbacks and undo our own partial insertion.
                for key, callback in tuple(layer._backward_hooks.items()):
                    if callback is observe:
                        del layer._backward_hooks[key]
                layer._is_full_backward_hook = mode
                raise
            registration = _Registration(ref(layer), handle, mode)
            engine._hooks.append(registration)
            engine._saliency_registration = registration
            # The observer is already registered under stream_module. Keeping
            # it as a plain reference avoids a second state_dict parameter path.
            object.__setattr__(engine, "saliency_input_module", layer)
            break


def backward_saliency_hook(engine, module, grad_in, grad_out, is_bias=False, change_grad=True):
    """Accept legacy direct hook calls with caller-supplied CPU map buffers."""
    if grad_in[0] is None or module.in_channels != 3:
        return grad_in
    capture = InputSaliency(
        engine.saliency_map, getattr(engine, "saliency_coverage_map", None),
        getattr(engine, "saliency_nonzero_coverage_map", None),
    )
    if getattr(engine, "diagnose_saliency_assembly", False):
        maps = engine.saliency_diagnostic_maps
        counts = getattr(engine, "saliency_diagnostic_write_count_maps", None)
        if counts is None:
            counts = {
                name: torch.zeros_like(value, dtype=torch.int32) if value is not None else None
                for name, value in maps.items() if name != "production"
            }
            engine.saliency_diagnostic_write_count_maps = engine.saliency_diagnostic_count_maps = counts
        capture.diagnostics = _Diagnostics(
            maps, counts, engine.saliency_diagnostic_records,
            engine._saliency_diagnostic_destination_coverage,
        )
        capture.probe = _ConvProbe(module, engine.saliency_old_indices, tuple(grad_in[0].shape))
        capture.probe.observe(grad_in, grad_out)
    capture.add(module.input_loc, grad_in[0])
    return grad_in
