"""Unit tests for Phase 2 (v0.2.0) external scoring across ADBC, Du, and baker's yeast."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import score_external_v2 as ext2


def _synthetic_v2_cohort(n=60, groups=15, *, tta_strong=True):
    rows = []
    for i in range(n):
        is_err = i < 8
        ref = 30
        pred = 14.0 if is_err else 30.1
        rows.append({
            "filename": f"ext2_{i:03d}.png",
            "group_id": f"grp_{i % groups:02d}",
            "isolate_id": f"grp_{i % groups:02d}",
            "source_split": "test" if i < 17 else "train",
            "reference_count": ref,
            "original_count": pred,
            "tta_mean": pred,
            "tta_std": (5.0 + 0.1 * i) if (is_err and tta_strong) else (0.05 if is_err else 0.3 + 0.01 * (i % 5)),
            "tta_cv": (0.35 + 0.01 * i) if (is_err and tta_strong) else (0.003 if is_err else 0.01 + 0.001 * (i % 5)),
            "laplacian_var": 250.0 + (i % 9),
            "exposure_clipped": (0.04 if tta_strong else 0.35) if is_err else 0.08 + 0.002 * (i % 7),
            "spatial_entropy": 3.0 + 0.05 * (i % 6),
            "diffuse_fraction": 0.05 + 0.005 * (i % 6),
        })
    return rows


class ExternalScoringV2Tests(unittest.TestCase):
    def test_protocol_v2_loads_and_catches_bundle_drift(self):
        protocol, rec = ext2.load_protocol_v2()
        self.assertEqual(protocol["protocol_version"], "v0.2.0-protocol")
        self.assertEqual(len(rec["sha256"]), 64)
        self.assertIn("petite_yeast", protocol["external_cohorts"])

        bundle = {
            "selected_main_cheap_comparator": protocol["evaluation"]["selected_main_cheap_comparator"],
            "frozen_parameters": {
                "tta_scaled_logistic": copy.deepcopy(protocol["frozen_parameters"]["tta_scaled_logistic"]),
                "image_quality_standardization": copy.deepcopy(protocol["frozen_parameters"]["image_quality_standardization"]),
                "source_thresholds_at_primary_fraction": {
                    k: {"threshold": v}
                    for k, v in protocol["frozen_parameters"]["source_thresholds_at_primary_fraction"].items()
                },
            },
        }
        ext2.verify_bundle_matches_protocol_v2(protocol, bundle)

        drifted = copy.deepcopy(bundle)
        drifted["frozen_parameters"]["source_thresholds_at_primary_fraction"]["tta_std"]["threshold"] += 0.1
        with self.assertRaises(ValueError):
            ext2.verify_bundle_matches_protocol_v2(protocol, drifted)

    def test_evaluate_cohort_v2_bootstrap_and_advancement(self):
        protocol, _ = ext2.load_protocol_v2()
        adbc_rep, adbc_rows = ext2.evaluate_cohort_v2(
            "adbc", _synthetic_v2_cohort(60, 60, tta_strong=True), protocol, bootstrap_resamples=30
        )
        du_rep, _ = ext2.evaluate_cohort_v2(
            "du", _synthetic_v2_cohort(60, 15, tta_strong=True), protocol, bootstrap_resamples=30
        )
        yeast_rep, _ = ext2.evaluate_cohort_v2(
            "petite_yeast", _synthetic_v2_cohort(40, 40, tta_strong=True), protocol, bootstrap_resamples=30
        )
        self.assertEqual(len(adbc_rows), 60)
        self.assertEqual(adbc_rep["overall"]["large_errors"], 8)
        self.assertIn("referred_10pct_tta_std", adbc_rows[0])
        self.assertIn("referred_frozen_diffuse_fraction", adbc_rows[0])

        verdict_pass = ext2.evaluate_advancement_v2(
            {"adbc": adbc_rep, "du": du_rep, "petite_yeast": yeast_rep}, protocol
        )
        self.assertTrue(verdict_pass["tta_std"]["advance_on_adbc_and_du"])
        self.assertTrue(verdict_pass["tta_cv"]["advance_on_adbc_and_du"])

        du_weak, _ = ext2.evaluate_cohort_v2(
            "du", _synthetic_v2_cohort(60, 15, tta_strong=False), protocol, bootstrap_resamples=30
        )
        verdict_fail = ext2.evaluate_advancement_v2(
            {"adbc": adbc_rep, "du": du_weak, "petite_yeast": yeast_rep}, protocol
        )
        self.assertFalse(verdict_fail["tta_std"]["advance_on_adbc_and_du"])


if __name__ == "__main__":
    unittest.main()
