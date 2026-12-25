"""Unit tests for Stage 4c calibration, tie-breaking, group CV, and rule selection."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import calibrate_agar_review as cal


class CalibrationTests(unittest.TestCase):
    def test_large_error_boundaries(self):
        # Verified zero uses absolute floor of 5.
        self.assertFalse(cal.is_large_error(4.99, 0))
        self.assertTrue(cal.is_large_error(5.0, 0))
        # Reference 20 -> max(5, 4) = 5.
        self.assertFalse(cal.is_large_error(24.9, 20))
        self.assertTrue(cal.is_large_error(25.0, 20))
        # Reference 50 -> max(5, 10) = 10.
        self.assertFalse(cal.is_large_error(59.9, 50))
        self.assertTrue(cal.is_large_error(60.0, 50))

    def test_evaluate_rule_deterministic_tie_breaking(self):
        rows = [
            {"filename": "c.jpg", "is_large_error": True},
            {"filename": "a.jpg", "is_large_error": False},
            {"filename": "b.jpg", "is_large_error": True},
            {"filename": "d.jpg", "is_large_error": False},
            {"filename": "e.jpg", "is_large_error": False},
        ]
        # Identical scores: top 20% (budget=1) must pick "a.jpg" (ascending filename).
        res = cal.evaluate_rule(rows, [1.0] * 5, 0.20)
        self.assertEqual(res["budget"], 1)
        self.assertEqual(res["referred_large_errors"], 0)
        self.assertEqual(res["accepted_large_errors"], 2)
        self.assertAlmostEqual(res["accepted_large_error_rate"], 2 / 4)

    def test_group_folds_are_disjoint(self):
        rows = [
            {"filename": f"{i:03d}.jpg", "group_id": f"g{i // 4}"}
            for i in range(40)
        ]
        folds = cal.group_folds(rows, k=5)
        self.assertEqual(len(folds), 40)
        seen = {}
        for row, fold in zip(rows, folds):
            gid = row["group_id"]
            if gid in seen:
                self.assertEqual(seen[gid], fold)
            else:
                seen[gid] = fold
        self.assertEqual(set(folds), {0, 1, 2, 3, 4})

    def test_logistic_calibration_separates_errors_and_handles_constant_labels(self):
        xs = [[math.log1p(10), math.log1p(0.1 * i)] for i in range(20)]
        ys = [i >= 15 for i in range(20)]
        model = cal.fit_logistic_l2(xs, ys, penalty=0.01)
        preds = cal.predict_logistic_scores(xs, model)
        self.assertGreater(min(preds[15:]), max(preds[:15]))

        const_model = cal.fit_logistic_l2(xs, [False] * 20, penalty=0.01)
        const_preds = cal.predict_logistic_scores(xs, const_model)
        self.assertTrue(all(0.0 < p < 1e-3 for p in const_preds))

    def test_calibrate_rules_end_to_end_and_cheap_selection(self):
        # Construct 100 synthetic plates across 25 groups where large errors
        # correlate strongly with view_std and moderately with spatial_entropy,
        # while predicted_count / blur / exposure are weak.
        rows = []
        for i in range(100):
            is_err = i < 12
            ref = 20
            pred = 10.0 if is_err else 20.5
            rows.append({
                "filename": f"plate_{i:03d}.jpg",
                "group_id": f"grp_{i // 4}",
                "capture_group": "bright",
                "reference_count": ref,
                "original_count": pred,
                "four_view_mean": pred,
                "view_std": (8.0 + 0.1 * i) if is_err else (0.2 + 0.01 * i),
                "laplacian_var": 100.0 + (i % 7),
                "exposure_clipped": 0.01 * (i % 5),
                "spatial_entropy": (5.0 + 0.05 * i) if is_err else (1.0 + 0.01 * i),
            })

        bundle, enriched = cal.calibrate_rules(rows)
        self.assertEqual(len(enriched), 100)
        self.assertEqual(bundle["overall"]["large_errors"], 12)
        self.assertEqual(bundle["selected_main_cheap_comparator"], "spatial_entropy")
        self.assertEqual(bundle["rules"]["stability_scaled"]["evaluation_mode"], "group_oof_cv")
        self.assertEqual(bundle["rules"]["image_quality"]["evaluation_mode"], "group_oof_cv")
        self.assertAlmostEqual(bundle["rules"]["stability_raw"]["primary"]["large_error_recall"], 10 / 12)
        self.assertIn("stability_scaled_logistic", bundle["frozen_parameters"])
        self.assertIn("source_thresholds_at_primary_fraction", bundle["frozen_parameters"])
        for rule in ("stability_raw", "stability_scaled", "predicted_count",
                     "image_blur", "image_exposure", "image_quality", "spatial_entropy", "random_review"):
            self.assertIsNotNone(bundle["frozen_parameters"]["source_thresholds_at_primary_fraction"][rule]["threshold"])


if __name__ == "__main__":
    unittest.main()
