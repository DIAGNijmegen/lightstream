"""CPU-only tests for spatial-order enumeration and neighborhood semantics."""
import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).with_name("spatial_order_analysis.py")
SPEC = importlib.util.spec_from_file_location("spatial_order_analysis_test", SOURCE)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


class SpatialOrderAnalysisTests(unittest.TestCase):
    def test_orders_are_bijections_and_round_trip(self):
        for height, width in ((56, 56), (28, 28), (14, 14), (7, 7), (5, 7)):
            for tile in (None, (8, 8), (4, 16), (16, 4)):
                perm = ANALYSIS.order(height, width, tile)
                inverse = ANALYSIS.inverse_permutation(perm)
                self.assertEqual(sorted(perm), list(range(height * width)))
                self.assertEqual([perm[inverse[i]] for i in range(height * width)], list(range(height * width)))

    def test_invalid_permutation_rejected(self):
        for values in ([0, 0], [1, 2], [-1, 0]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ANALYSIS.inverse_permutation(values)

    def test_small_ragged_shape_matches_independent_dense_oracle(self):
        # Independently enumerate every q,k pair with direct window membership.
        height, width, kernel = 9, 11, 3
        dense_links = set()
        for qy in range(height):
            for qx in range(width):
                y0 = max(0, min(qy - 1, height - kernel))
                x0 = max(0, min(qx - 1, width - kernel))
                for ky in range(height):
                    for kx in range(width):
                        if y0 <= ky < y0 + kernel and x0 <= kx < x0 + kernel:
                            dense_links.add((qy * width + qx, ky * width + kx))
        for tile in (None, (4, 4), (2, 8)):
            perm = ANALYSIS.order(height, width, tile)
            inverse = ANALYSIS.inverse_permutation(perm)
            observed = set()
            for qy in range(height):
                for qx in range(width):
                    q = qy * width + qx
                    for ky, kx, _rpy, _rpx in ANALYSIS.neighbors(qy, qx, height, width, kernel):
                        observed.add((q, ky * width + kx))
            self.assertEqual(observed, dense_links)
            mapped_pairs = {(inverse[q] // 16, inverse[k] // 16) for q, k in observed}
            self.assertEqual(mapped_pairs, ANALYSIS.scheduled_pairs(height, width, inverse, kernel, block_size=16))

    def test_all_49_neighbors_and_rpb_indices_survive_four_stage_permutations(self):
        for height in ANALYSIS.STAGES:
            layouts = []
            for tile in (None, *ANALYSIS.TILES):
                perm = ANALYSIS.order(height, height, tile)
                layouts.append((perm, ANALYSIS.inverse_permutation(perm)))
            for y in range(height):
                for x in range(height):
                    row_values = ANALYSIS.neighbors(y, x, height, height)
                    self.assertEqual(len(row_values), 49)
                    for perm, inverse in layouts:
                        q_new = inverse[y * height + x]
                        recovered_q = perm[q_new]
                        self.assertEqual(recovered_q, y * height + x)
                        mapped = []
                        for ky, kx, rpy, rpx in row_values:
                            k_new = inverse[ky * height + kx]
                            recovered_k = perm[k_new]
                            key_y, key_x = recovered_k // height, recovered_k % height
                            mapped.append((key_y, key_x, (key_y - y) + 6, (key_x - x) + 6))
                        expected = [(ky, kx, (ky - y) + 6, (kx - x) + 6)
                                    for ky, kx, _rpy, _rpx in row_values]
                        self.assertEqual(mapped, expected)
                        self.assertTrue(all(0 <= iy < 13 and 0 <= ix < 13
                                            for _ky, _kx, iy, ix in mapped))

    def test_primary_cost_uses_full_ragged_tiles_and_tie_selects_row(self):
        report = ANALYSIS.analyze()
        self.assertEqual(report["decision"], "stop_no_stage_strictly_improves")
        for stage in report["stages"]:
            self.assertEqual(stage["selected_layout"], "row")
            for layout in stage["layouts"]:
                self.assertEqual(layout["scheduled_tile_positions"],
                                 layout["scheduled_block_pairs"] * 64 * 64)
        self.assertEqual(ANALYSIS.block_work(7, 7, {(0, 0)})["scheduled_tile_positions"], 4096)
        self.assertEqual(ANALYSIS.block_work(7, 7, {(0, 0)})["valid_clipped_positions"], 2401)


if __name__ == "__main__":
    unittest.main()
