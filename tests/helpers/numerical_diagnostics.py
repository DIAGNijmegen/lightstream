"""Failure-only diagnostics for tiled CUDA comparisons. Never change the verdict."""

import math

import numpy as np
import torch


def _ratio(numerator, denominator):
    """Treat exact zero over zero as agreement, other zero divisions as infinite."""
    return torch.where(denominator == 0,
                       torch.where(numerator == 0, 0.0, math.inf),
                       numerator / denominator)


def _regions(error, plan):
    """Summarize input and dense stride-one errors in full-image coordinates."""
    if plan is None or error.ndim != 4 or tuple(error.shape[-2:]) != plan["size"]:
        return ""
    height, width = plan["size"]
    y, x = np.ogrid[:height, :width]
    horizontal = np.isin(y, plan["rows"])
    vertical = np.isin(x, plan["cols"])
    edge_y = (y == 0) | (y == height - 1)
    edge_x = (x == 0) | (x == width - 1)
    border = edge_x | edge_y
    interior = ~border
    masks = {
        "horizontal": horizontal & ~vertical & interior,
        "vertical": vertical & ~horizontal & interior,
        "crossing": horizontal & vertical & interior,
        "edge": edge_x ^ edge_y,
        "corner": edge_x & edge_y,
        "interior": interior & ~horizontal & ~vertical,
    }
    spatial = error.amax(dim=(0, 1)).detach().cpu().numpy()
    return " ".join(f"{key}={spatial[mask].max():.3g}"
                    for key, mask in masks.items() if mask.any())


def spatial_grid(engine, image):
    """Collect actual tile and crop boundaries for the stride-one test fixtures."""
    rows, cols = set(), set()
    height, width = image.shape[-2:]
    state = engine._forward_state
    tile_h, tile_w = engine.tile_shape[-2:]
    for y, x, sides in state.tiles:
        rows.update((y, y + tile_h))
        cols.update((x, x + tile_w))
        if not state.reducer_head_map:
            crop = engine._assembly()._get_tile_lost_for_sides(sides, engine.geometry.tile_output_lost_all[0])
            rows.update((y + int(crop.top), y + tile_h - int(crop.bottom)))
            cols.update((x + int(crop.left), x + tile_w - int(crop.right)))

    def band(bounds, length):
        return [i for b in bounds if 0 < b < length for i in (b - 1, b)]

    return {"size": (height, width), "rows": band(rows, height), "cols": band(cols, width)}


def describe(path, reference, actual, rtol, atol, grid):
    """Rank by elementwise error divided by its own reference-based allowance."""
    delta = (actual.double() - reference.double()).abs()
    scale = reference.double().abs()
    ratio = _ratio(delta, atol + rtol * scale)
    flat = int(ratio.argmax())
    index = tuple(int(i) for i in np.unravel_index(flat, tuple(reference.shape)))
    count = int((ratio > 1).sum())
    norm = torch.linalg.vector_norm(delta)
    rel_l2 = _ratio(norm, torch.linalg.vector_norm(scale))
    score = float(ratio[index])
    message = (
        f"{path}: mismatch at {index}; max abs={float(delta.max()):.6g}, "
        f"max rel={float(_ratio(delta, scale).max()):.6g}, "
        f"error/allowance={score:.6g}, rms={float(norm)/math.sqrt(delta.numel()):.6g}, "
        f"relative L2={float(rel_l2):.6g}, outside={count}/{delta.numel()} "
        f"({count/delta.numel():.3%})"
    )
    if path in ("input_gradient", "output"):
        message += " " + _regions(delta, grid)
    return score, path, index, message


def reduction_evidence(native, tiled, reference, actual, grid):
    """Separate operand changes from final reduction order for one coefficient.

    The example probe reconstructs spatial products and uses math.fsum on
    already-computed scalar products. It cannot undo operand rounding.
    """
    from examples.tiling._probes import _spatial_sum

    if len(native.calls) != 1 or not tiled.calls:
        return "inconclusive: missing or shared convolution calls"
    shape = native.calls[0].gradient.shape
    left, total = _spatial_sum(native, shape)
    right, tiled_total = _spatial_sum(tiled, shape)
    magnitude = math.fsum(abs(float(v)) for v in left.flat)
    gap = abs(actual - reference)
    condition = magnitude / abs(total) if total else math.inf
    normalized = gap / magnitude if magnitude else (math.inf if gap else 0.0)
    spatial = np.abs(left - right)
    if not np.isfinite(spatial).all():
        return "inconclusive: nonfinite products"
    verdict = "unresolved contribution difference"
    if np.array_equal(left, right) and total == tiled_total and gap:
        verdict = "consistent with reduction order, not proof"
    regions = _regions(torch.from_numpy(spatial)[None, None], grid)
    return (
        f"{verdict}; native/tiled fsum={total:.17g}/{tiled_total:.17g}, "
        f"reduction deltas={reference-total:.4g}/{actual-tiled_total:.4g}, "
        f"sum_abs={magnitude:.5g}, condition={condition:.4g}, "
        f"gap/sum_abs={normalized:.4g}, spatial max={spatial.max():.4g} {regions}"
    )
