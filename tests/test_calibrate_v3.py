"""Unit tests for Phase 3 AGAR calibration of ZIP-FPN single-pass, TTA, and hybrid rules."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import calibrate_agar_v3 as cal3


class CalibrationV3Tests(unittest.TestCase):
    def test_calibrate_rules_v3_end_to_end_and_oof_fusion(self):
        rows = []
        for i in range(60):
            err = (i % 10 == 0)  # 6 large errors (10%)
            ref = 50
            pred = 80.0 if err else 50.5
            rows.append(
                {
                    "filename": f"plate_{i:04d}.jpg",
                    "group_id": f"g_{i // 2:03d}",
                    "capture_group": "bright",
                    "reference_count": ref,
                    "original_count": pred,
                    "tta_mean": pred,
                    "tta_std": 8.0 if err else 0.4,
                    "tta_cv": 0.12 if err else 0.01,
                    "zip_cv": 0.15 if err else 0.01,
                    "zip_occ_entropy": 0.25 if err else 0.02,
                    "laplacian_var": 80.0 if err else 400.0,
                    "exposure_clipped": 0.05,
                    "spatial_entropy": 5.5 if err else 3.0,
                    "diffuse_fraction": 0.18 if err else 0.03,
                }
            )

        bundle, enriched = cal3.calibrate_rules_v3(rows, cv_folds=5, seed=2026)
        self.assertEqual(bundle["overall"]["n"], 60)
        self.assertEqual(bundle["overall"]["large_errors"], 6)
        self.assertEqual(len(enriched), 60)

        # Primary ZIP single-pass & fused rules should catch all 6 errors at 10% review
        for rule in ("zip_cv", "zip_occ_entropy", "diffuse_fraction", "tta_cv", "zip_tta_fused", "diffuse_tta_fused"):
            self.assertIn(rule, bundle["rules"])
            self.assertAlmostEqual(bundle["rules"][rule]["primary"]["accepted_large_error_rate"], 0.0)
            self.assertAlmostEqual(bundle["rules"][rule]["primary"]["large_error_recall"], 1.0)
            self.assertGreater(bundle["rules"][rule]["auroc"], 0.95)
            self.assertIn(rule, bundle["frozen_parameters"]["source_thresholds_at_primary_fraction"])

        # Main cheap comparator is chosen strictly from CHEAP_COMPARATORS_V3
        self.assertIn(bundle["selected_main_cheap_comparator"], cal3.CHEAP_COMPARATORS_V3)
        self.assertEqual(bundle["rules"]["zip_tta_fused"]["evaluation_mode"], "group_oof_cv")
        self.assertEqual(bundle["rules"]["zip_cv"]["evaluation_mode"], "direct")


if __name__ == "__main__":
    unittest.main()
