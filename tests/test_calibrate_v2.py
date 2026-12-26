"""Unit tests for Phase 2 calibration (calibrate_agar_v2.py)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import calibrate_agar_v2 as cal2


class CalibrationV2Tests(unittest.TestCase):
    def test_calibrate_rules_v2_end_to_end_and_cheap_selection(self):
        rows = []
        for i in range(100):
            is_err = i < 10
            ref = 30
            pred = 12.0 if is_err else 30.2
            rows.append({
                "filename": f"v2_{i:03d}.jpg",
                "group_id": f"g_{i // 4}",
                "capture_group": "bright",
                "reference_count": ref,
                "original_count": pred,
                "tta_mean": pred,
                "tta_std": (6.0 + 0.1 * i) if is_err else (0.3 + 0.01 * (i % 5)),
                "tta_cv": (0.45 + 0.01 * i) if is_err else (0.02 + 0.001 * (i % 5)),
                "laplacian_var": 150.0 + (i % 7),
                "exposure_clipped": 0.02 + 0.001 * (i % 5),
                "spatial_entropy": 2.0 + 0.05 * (i % 6),
                "diffuse_fraction": (0.85 + 0.005 * i) if is_err else (0.10 + 0.002 * (i % 6)),
            })

        bundle, enriched = cal2.calibrate_rules_v2(rows)
        self.assertEqual(len(enriched), 100)
        self.assertEqual(bundle["overall"]["large_errors"], 10)
        self.assertEqual(bundle["selected_main_cheap_comparator"], "diffuse_fraction")
        self.assertEqual(bundle["rules"]["tta_scaled"]["evaluation_mode"], "group_oof_cv")
        self.assertAlmostEqual(bundle["rules"]["tta_cv"]["primary"]["large_error_recall"], 1.0)
        self.assertIn("tta_scaled_logistic", bundle["frozen_parameters"])
        for rule in ("tta_cv", "tta_std", "tta_scaled", "predicted_count", "image_blur",
                     "image_exposure", "image_quality", "spatial_entropy", "diffuse_fraction", "random_review"):
            self.assertIsNotNone(
                bundle["frozen_parameters"]["source_thresholds_at_primary_fraction"][rule]["threshold"]
            )


if __name__ == "__main__":
    unittest.main()
