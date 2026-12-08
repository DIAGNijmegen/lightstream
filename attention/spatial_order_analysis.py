#!/usr/bin/env python3
"""CPU-only estimate of block-mask work under spatial token reorderings.

No third-party packages are required. The model exactly enumerates the
shifted neighborhood links used by the harness, maps original coordinates to
permuted token indices, then counts 64x64 query/key blocks that contain at
least one link. This is a block-work proxy, not a latency model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


STAGES = (56, 28, 14, 7)
DEPTHS = (3, 4, 6, 5)  # NAT-Mini transformer blocks per stage.
TILES = ((8, 8), (4, 16), (16, 4))
BLOCK_SIZE = 64


def shifted_start(position: int, length: int, kernel: int, dilation: int = 1) -> int:
    extent = (kernel - 1) * dilation + 1
    left = (kernel // 2) * dilation
    return max(0, min(position - left, max(length - extent, 0)))


def neighbors(y: int, x: int, height: int, width: int, kernel: int = 7,
              dilation: int = 1) -> tuple[tuple[int, int, int, int], ...]:
    """Return (key_y,key_x,rpb_y,rpb_x) for the shifted KxK window."""
    sy = shifted_start(y, height, kernel, dilation)
    sx = shifted_start(x, width, kernel, dilation)
    result = []
    for iy in range(kernel):
        ky = sy + iy * dilation
        for ix in range(kernel):
            kx = sx + ix * dilation
            result.append((ky, kx, (ky - y) // dilation + kernel - 1,
                           (kx - x) // dilation + kernel - 1))
    return tuple(result)


def order(height: int, width: int, tile: tuple[int, int] | None) -> list[int]:
    """Original row-major token IDs in new sequence order."""
    if tile is None:
        return list(range(height * width))
    th, tw = tile
    return [y * width + x
            for y0 in range(0, height, th)
            for x0 in range(0, width, tw)
            for y in range(y0, min(y0 + th, height))
            for x in range(x0, min(x0 + tw, width))]


def inverse_permutation(permuted_original_ids: Iterable[int]) -> list[int]:
    """Map each original row-major ID to its new sequence index."""
    values = list(permuted_original_ids)
    inverse = [-1] * len(values)
    for new_id, original_id in enumerate(values):
        if original_id < 0 or original_id >= len(values) or inverse[original_id] != -1:
            raise ValueError("order must be a permutation of 0..N-1")
        inverse[original_id] = new_id
    if any(v < 0 for v in inverse):
        raise ValueError("order must be a permutation of 0..N-1")
    return inverse


def scheduled_pairs(height: int, width: int, inverse: list[int], kernel: int = 7,
                    dilation: int = 1, block_size: int = BLOCK_SIZE) -> set[tuple[int, int]]:
    """Enumerate all scheduled (query block, key block) pairs via KxK links."""
    pairs: set[tuple[int, int]] = set()
    for y in range(height):
        for x in range(width):
            q_new = inverse[y * width + x]
            q_block = q_new // block_size
            for ky, kx, _rpy, _rpx in neighbors(y, x, height, width, kernel, dilation):
                k_new = inverse[ky * width + kx]
                pairs.add((q_block, k_new // block_size))
    return pairs


def block_work(height: int, width: int, pairs: set[tuple[int, int]],
               block_size: int = BLOCK_SIZE) -> dict[str, int]:
    n = height * width
    blocks = (n + block_size - 1) // block_size
    lengths = [min(block_size, n - i * block_size) for i in range(blocks)]
    scheduled = len(pairs) * block_size * block_size
    useful = n * (7 * 7)
    return {
        "scheduled_block_pairs": len(pairs),
        # Kernels still operate on complete 64x64 tiles, including ragged tails.
        "scheduled_tile_positions": scheduled,
        # Secondary estimate, clipping each ragged tile to its valid sequence tail.
        "valid_clipped_positions": sum(lengths[q] * lengths[k] for q, k in pairs),
        "useful_neighborhood_positions": useful,
        "useful_neighbor_utilization": useful / scheduled if scheduled else 0.0,
    }


def analyze() -> dict:
    stages = []
    for height, depth in zip(STAGES, DEPTHS):
        layouts = [("row", None)] + [(f"tile_{th}x{tw}", (th, tw)) for th, tw in TILES]
        rows = []
        for name, tile in layouts:
            perm = order(height, height, tile)
            inv = inverse_permutation(perm)
            work = block_work(height, height, scheduled_pairs(height, height, inv))
            rows.append({"layout": name, "tile": list(tile) if tile else None,
                         "depth": depth, "permutation_sha256": _sha_perm(perm), **work})
        # Stable candidate order makes row the winner on ties.
        chosen = min(rows, key=lambda row: row["scheduled_tile_positions"])
        stages.append({"height": height, "width": height, "depth": depth,
                       "layouts": rows, "selected_layout": chosen["layout"],
                       "strict_improvement_over_row": any(
                           r["scheduled_tile_positions"] < rows[0]["scheduled_tile_positions"]
                           for r in rows[1:])})
    weighted = {}
    for layout in ["row", *(f"tile_{th}x{tw}" for th, tw in TILES)]:
        weighted[layout] = {
            "depth_weighted_scheduled_tile_positions": sum(
                row["depth"] * next(r["scheduled_tile_positions"] for r in row["layouts"] if r["layout"] == layout)
                for row in stages),
            "depth_weighted_valid_clipped_positions": sum(
                row["depth"] * next(r["valid_clipped_positions"] for r in row["layouts"] if r["layout"] == layout)
                for row in stages),
        }
    any_improvement = any(s["strict_improvement_over_row"] for s in stages)
    return {"analysis": "nat_mini_spatial_ordering_blockmask64_cpu",
            "block_size": BLOCK_SIZE, "kernel_size": 7, "dilation": 1,
            "stages": stages, "depth_weighted_totals": weighted,
            "decision": "spatial_candidate_improves_at_least_one_stage" if any_improvement else "stop_no_stage_strictly_improves",
            "method": {
                "enumeration": "For every query, enumerate its exact shifted 7x7 neighborhood and map original row-major query/key IDs through the original-to-new inverse permutation; deduplicate query/key block pairs.",
                "primary_cost": "scheduled_block_pairs * 64 * 64; full tiles count even when the sequence tail is ragged",
                "secondary_cost": "sum of valid query count * valid key count per scheduled block pair, clipping only final sequence blocks",
                "useful_work": "49 neighborhood positions per query",
                "limitations": ["proxy counts scheduled block matrix positions, not runtime or speedup", "excludes permutation/copy costs and compiler/kernel optimization", "only square tiles 8x8, 4x16, 16x4 and row order at BlockMask64 are tested", "does not rule out different Q/K tilings, padding, Morton order, or other block sizes"]}}


def _sha_perm(values: list[int]) -> str:
    import hashlib
    return hashlib.sha256(",".join(map(str, values)).encode()).hexdigest()


def write_reports(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "spatial_order_analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = ["height", "width", "depth", "layout", "tile", "permutation_sha256",
              "scheduled_block_pairs", "scheduled_tile_positions", "valid_clipped_positions",
              "useful_neighborhood_positions", "useful_neighbor_utilization", "selected"]
    with (output / "spatial_order_analysis.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for stage in report["stages"]:
            for layout in stage["layouts"]:
                writer.writerow({"height": stage["height"], "width": stage["width"],
                                 **{k: layout[k] for k in fields if k in layout},
                                 "selected": layout["layout"] == stage["selected_layout"]})
    lines = ["# Spatial token ordering CPU analysis", "",
             "Exact shifted 7×7 neighbor links were enumerated after mapping original coordinates through each layout’s original-to-new permutation. Candidate mask size is 64.", "",
             "Primary cost is scheduled block pairs × 4096 positions because a ragged final block still occupies a full kernel tile. Valid-clipped positions are a secondary estimate. Neither is a latency or speedup claim.", "",
             "| Stage | Depth | Layout | Block pairs | Scheduled tile positions | Valid-clipped positions | Useful positions | Utilization | Selected |",
             "|---:|---:|---|---:|---:|---:|---:|---:|:---:|"]
    for stage in report["stages"]:
        for layout in stage["layouts"]:
            lines.append(f"| {stage['height']}×{stage['width']} | {stage['depth']} | {layout['layout']} | {layout['scheduled_block_pairs']} | {layout['scheduled_tile_positions']} | {layout['valid_clipped_positions']} | {layout['useful_neighborhood_positions']} | {layout['useful_neighbor_utilization']:.4f} | {'yes' if layout['layout'] == stage['selected_layout'] else ''} |")
    lines += ["", "## Depth-weighted totals", "", "| Layout | Scheduled tile positions | Valid-clipped positions |", "|---|---:|---:|"]
    for layout, counts in report["depth_weighted_totals"].items():
        lines.append(f"| {layout} | {counts['depth_weighted_scheduled_tile_positions']} | {counts['depth_weighted_valid_clipped_positions']} |")
    lines += ["", f"Decision: **{report['decision']}**.", "",
              "This estimate excludes permutation/copy overhead and compiler/kernel behavior. It tests row, 8×8, 4×16 and 16×4 tiles at BlockMask64 only; it does not rule out different Q/K tilings, padding, Morton order or other block sizes.", ""]
    (output / "spatial_order_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results" / "spatial_order_analysis")
    args = parser.parse_args()
    report = analyze()
    write_reports(report, args.output_dir)
    print(f"Decision: {report['decision']}")
    print("Stage    Layout       Blocks   Scheduled positions   Valid-clipped   Useful/utilization")
    for stage in report["stages"]:
        for layout in stage["layouts"]:
            print(f"{stage['height']:>2}x{stage['width']:<2}    {layout['layout']:<11}"
                  f" {layout['scheduled_block_pairs']:>5} {layout['scheduled_tile_positions']:>21}"
                  f" {layout['valid_clipped_positions']:>16}"
                  f" {layout['useful_neighborhood_positions']:>7}/{layout['useful_neighbor_utilization']:.4f}")
    print(f"Reports: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
