"""Unit tests for Stage 5 locked external evaluation, frozen thresholds, and cluster bootstrap."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import score_external_cohorts as ext


def _synthetic_cohort(n=60, groups=15, *, stability_strong=True):
    rows = []
    for i in range(n):
        is_err = i < 10
        ref = 25
        pred = 10.0 if is_err else 25.2
        rows.append({
            "filename": f"ext_{i:03d}.jpg",
            "group_id": f"iso_{i % groups:02d}",
            "isolate_id": f"iso_{i % groups:02d}",
            "reference_count": ref,
            "original_count": pred,
            "four_view_mean": pred,
            "view_std": (5.0 + 0.1 * i) if (is_err and stability_strong) else (0.05 if is_err else 0.2 + 0.01 * (i % 5)),
            "laplacian_var": 200.0 + (i % 10),
            "exposure_clipped": (0.05 if stability_strong else 0.30) if is_err else 0.08 + 0.002 * (i % 7),
            "spatial_entropy": 2.5 + 0.05 * (i % 6),
        })
    return rows


class ExternalScoringTests(unittest.TestCase):
    def test_protocol_loads_and_bundle_verification_catches_drift(self):
        protocol, record = ext.load_protocol()
        self.assertEqual(protocol["protocol_version"], "v0.1.0-protocol")
        self.assertEqual(len(record["sha256"]), 64)

        matching_bundle = {
            "selected_main_cheap_comparator": protocol["evaluation"]["selected_main_cheap_comparator"],
            "frozen_parameters": {
                "stability_scaled_logistic": copy.deepcopy(protocol["frozen_parameters"]["stability_scaled_logistic"]),
                "image_quality_standardization": copy.deepcopy(protocol["frozen_parameters"]["image_quality_standardization"]),
                "source_thresholds_at_primary_fraction": {
                    k: {"threshold": v}
                    for k, v in protocol["frozen_parameters"]["source_thresholds_at_primary_fraction"].items()
                },
            },
        }
        ext.verify_bundle_matches_protocol(protocol, matching_bundle)

        drifted = copy.deepcopy(matching_bundle)
        drifted["frozen_parameters"]["source_thresholds_at_primary_fraction"]["stability_raw"]["threshold"] += 0.01
        with self.assertRaises(ValueError):
            ext.verify_bundle_matches_protocol(protocol, drifted)

    def test_frozen_threshold_handles_all_referred_and_none_referred(self):
        rows = [{"filename": f"{i}.jpg", "is_large_error": i == 0} for i in range(4)]
        all_ref = ext.evaluate_frozen_threshold(rows, [1.0, 2.0, 3.0, 4.0], threshold=0.5)
        self.assertEqual(all_ref["referred_count"], 4)
        self.assertEqual(all_ref["accepted_n"], 0)
        self.assertIsNone(all_ref["accepted_large_error_rate"])
        self.assertEqual(all_ref["large_error_recall"], 1.0)

        none_ref = ext.evaluate_frozen_threshold(rows, [1.0, 2.0, 3.0, 4.0], threshold=5.0)
        self.assertEqual(none_ref["referred_count"], 0)
        self.assertEqual(none_ref["accepted_n"], 4)
        self.assertAlmostEqual(none_ref["accepted_large_error_rate"], 0.25)
        self.assertEqual(none_ref["large_error_recall"], 0.0)

    def test_evaluate_cohort_deterministic_bootstrap_and_advancement(self):
        protocol, _ = ext.load_protocol()
        adbc_rows = _synthetic_cohort(60, groups=60, stability_strong=True)
        du_rows = _synthetic_cohort(60, groups=15, stability_strong=True)

        rep1, enriched1 = ext.evaluate_cohort("adbc", adbc_rows, protocol, bootstrap_resamples=40)
        rep2, _ = ext.evaluate_cohort("adbc", adbc_rows, protocol, bootstrap_resamples=40)
        self.assertEqual(len(enriched1), 60)
        self.assertEqual(rep1["cluster_bootstrap"], rep2["cluster_bootstrap"])
        self.assertEqual(rep1["overall"]["large_errors"], 10)
        self.assertEqual(rep1["overall"]["large_error_undercounts"], 10)
        self.assertEqual(rep1["overall"]["large_error_overcounts"], 0)
        self.assertIn("referred_10pct_stability_raw", enriched1[0])
        self.assertIn("referred_frozen_image_exposure", enriched1[0])

        du_rep, _ = ext.evaluate_cohort("du", du_rows, protocol, bootstrap_resamples=40)
        verdict_pass = ext.evaluate_advancement(rep1, du_rep, protocol)
        self.assertTrue(verdict_pass["stability_raw"]["advance"])

        du_weak, _ = ext.evaluate_cohort("du", _synthetic_cohort(60, groups=15, stability_strong=False), protocol, bootstrap_resamples=40)
        verdict_fail = ext.evaluate_advancement(rep1, du_weak, protocol)
        self.assertFalse(verdict_fail["stability_raw"]["advance"])


if __name__ == "__main__":
    unittest.main()
