"""Unit tests for Phase 2 ResNet-34 FPN geometry, mosaic conservation, and uncertainty math."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agar_fpn_v2 as v2


class AgarFpnV2Tests(unittest.TestCase):
    def test_letterbox_maps_center_and_conserves_count(self):
        # Wide 2000x1000 image -> scaled to 512x256 with dy=128.
        w, h, dx, dy = v2.letterbox_geometry(2000, 1000, side=512)
        self.assertEqual((w, h, dx, dy), (512, 256, 0, 128))
        pts = v2.map_points_letterbox([(1000.0, 500.0), (0.0, 0.0)], 2000, 1000, side=512)
        self.assertAlmostEqual(pts[0][0], 256.0)
        self.assertAlmostEqual(pts[0][1], 256.0)
        self.assertAlmostEqual(pts[1][0], 0.0)
        self.assertAlmostEqual(pts[1][1], 128.0)

        grid = v2.points_to_grid_list(pts, side=512, stride=4)
        self.assertEqual(sum(sum(row) for row in grid), 2.0)

    def test_zoom_out_and_mosaic_conserve_exact_counts_and_quadrants(self):
        pts = [(100.0, 200.0), (400.0, 450.0), (256.0, 256.0)]
        zoomed = v2.map_points_zoom_out(pts, scale=0.75, ox=50, oy=60)
        self.assertEqual(len(zoomed), 3)
        for x, y in zoomed:
            self.assertTrue(0.0 <= x < 512.0 and 0.0 <= y < 512.0)

        q0 = [(100.0, 100.0)]
        q1 = [(200.0, 100.0), (300.0, 200.0)]
        q2 = []
        q3 = [(400.0, 400.0)]
        mosaic = v2.map_points_mosaic([q0, q1, q2, q3], side=512)
        self.assertEqual(len(mosaic), 4)
        # Quadrant 0 stays in [0, 256)x[0, 256); Quadrant 3 moves into [256, 512)x[256, 512).
        self.assertAlmostEqual(mosaic[0][0], 50.0)
        self.assertAlmostEqual(mosaic[0][1], 50.0)
        self.assertAlmostEqual(mosaic[-1][0], 456.0)
        self.assertAlmostEqual(mosaic[-1][1], 456.0)
        grid = v2.points_to_grid_list(mosaic, side=512, stride=4)
        self.assertEqual(sum(sum(row) for row in grid), 4.0)

    def test_relative_spread_avoids_high_count_bias(self):
        # Unstable low count (pred=5, std=2) has higher CV than stable dense count (pred=100, std=5).
        _, low_sd, low_cv = v2.relative_spread([3.0, 7.0], anchor_count=5.0)
        _, high_sd, high_cv = v2.relative_spread([95.0, 105.0], anchor_count=100.0)
        self.assertLess(low_sd, high_sd)
        self.assertGreater(low_cv, high_cv)

    def test_selection_summary_counts_bands_and_large_errors(self):
        train = [{"reference_count": 10}, {"reference_count": 12}, {"reference_count": 14}]
        rows = [
            {"predicted_count": 0.5, "reference_count": 0},
            {"predicted_count": 16.0, "reference_count": 10},   # |6| >= max(5, 2) -> large
            {"predicted_count": 50.0, "reference_count": 50},
            {"predicted_count": 100.0, "reference_count": 150}, # |50| >= max(5, 30) -> large
        ]
        summary = v2.selection_summary_v2(rows, train)
        self.assertEqual(summary["training_median"], 12)
        self.assertEqual(summary["overall"]["n"], 4)
        self.assertEqual(summary["overall"]["large_errors"], 2)
        self.assertEqual(summary["by_reference_count"]["empty"]["large_errors"], 0)
        self.assertEqual(summary["by_reference_count"]["100+"]["large_errors"], 1)


if __name__ == "__main__":
    unittest.main()
