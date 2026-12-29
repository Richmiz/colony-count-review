"""Unit tests for Phase 3 external scoring, protocol v0.3.0 verification, and U-CQR integration."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import score_external_v3 as ext3


class ExternalScoringV3Tests(unittest.TestCase):
    def test_protocol_v3_loads_and_catches_bundle_drift(self):
        protocol, rec = ext3.load_protocol_v3()
        self.assertEqual(protocol["protocol_version"], "v0.3.0-protocol")
        self.assertEqual(protocol["external_cohorts"]["rodrigues"]["expected_images"], 913)
        self.assertEqual(len(rec["sha256"]), 64)

        bundle = {
            "selected_main_cheap_comparator": protocol["evaluation"]["selected_main_cheap_comparator"],
            "frozen_parameters": {
                "tta_scaled_logistic": dict(protocol["frozen_parameters"]["tta_scaled_logistic"]),
                "image_quality_standardization": dict(protocol["frozen_parameters"]["image_quality_standardization"]),
                "source_thresholds_at_primary_fraction": {
                    rule: {"threshold": val}
                    for rule, val in protocol["frozen_parameters"]["source_thresholds_at_primary_fraction"].items()
                },
            },
        }
        ext3.verify_bundle_matches_protocol_v3(protocol, bundle)

        drifted = copy.deepcopy(bundle)
        drifted["frozen_parameters"]["source_thresholds_at_primary_fraction"]["zip_occ_entropy"]["threshold"] += 0.1
        with self.assertRaises(ValueError):
            ext3.verify_bundle_matches_protocol_v3(protocol, drifted)

        # Verify Rodrigues CSV manifest matches under both CRLF and LF line endings
        import tempfile
        manifest_path = Path(__file__).resolve().parents[1] / protocol["pinned_artifacts"]["rodrigues_manifest_file"]
        expected_sha = protocol["pinned_artifacts"]["rodrigues_manifest_sha256"]
        self.assertTrue(ext3.csv_manifest_sha256_matches(manifest_path, expected_sha))
        with tempfile.TemporaryDirectory() as tmp:
            lf_copy = Path(tmp) / "rodrigues_lf.csv"
            lf_copy.write_bytes(manifest_path.read_bytes().replace(b"\r\n", b"\n"))
            self.assertTrue(ext3.csv_manifest_sha256_matches(lf_copy, expected_sha))

    def test_evaluate_cohort_v3_end_to_end_with_ucqr_and_advancement(self):
        protocol, _ = ext3.load_protocol_v3()
        source_cal_ref = {
            "zip_cv": [0.01 + 0.002 * i for i in range(40)],
            "zip_occ_entropy": [0.05 + 0.01 * i for i in range(40)],
            "diffuse_fraction": [0.02 + 0.003 * i for i in range(40)],
            "tta_cv": [0.005 + 0.001 * i for i in range(40)],
        }

        def make_rows(prefix, n=80):
            rows = []
            for i in range(n):
                err = (i % 8 == 0)  # 10 large errors (12.5%)
                ref = 50
                pred = 80.0 if err else 51.0
                rows.append(
                    {
                        "filename": f"{prefix}_{i:04d}.jpg",
                        "group_id": f"{prefix}_g{i // 2:03d}",
                        "isolate_id": "",
                        "source_split": "test",
                        "species": "E. coli" if i % 2 == 0 else "S. aureus",
                        "reference_count": ref,
                        "original_count": pred,
                        "tta_mean": pred,
                        "tta_std": (9.0 if err else 0.5) + 0.001 * i,
                        "tta_cv": (0.18 if err else 0.015) + 1e-4 * i,
                        "zip_cv": (0.20 if err else 0.012) + 1e-4 * i,
                        "zip_occ_entropy": (0.50 if err else 0.06) + 2e-4 * i,
                        "laplacian_var": 300.0 + i,
                        "exposure_clipped": 0.01 + 1e-5 * i,
                        "spatial_entropy": (5.0 if err else 3.0) + 1e-3 * i,
                        "diffuse_fraction": (0.22 if err else 0.03) + 1e-4 * i,
                    }
                )
            return rows

        reports = {}
        for name in ("adbc", "du", "petite_yeast", "rodrigues"):
            rep, enriched = ext3.evaluate_cohort_v3(
                name,
                make_rows(name),
                protocol,
                source_cal_ref,
                bootstrap_resamples=40,
                ucqr_trials=40,
            )
            self.assertEqual(rep["overall"]["n"], 80)
            self.assertEqual(len(enriched), 80)
            self.assertGreater(rep["matched_review"]["zip_occ_entropy"]["auroc"], 0.95)
            self.assertIn("m=30", rep["ucqr_transfer"])
            self.assertIn("zip_occ_tta_ucqr", rep["ucqr_transfer"]["m=30"]["rules"])
            rf = rep["ucqr_transfer"]["m=30"]["rules"]["zip_occ_entropy"]["achieved_review_fraction"]["mean"]
            self.assertTrue(0.04 <= rf <= 0.18, msg=f"Unexpected U-CQR review fraction: {rf}")
            reports[name] = rep

        adv = ext3.evaluate_advancement_v3(reports, protocol)
        self.assertTrue(adv["zip_occ_entropy"]["passes_sealed_rodrigues"])
        self.assertTrue(adv["zip_occ_entropy"]["passes_all_four_cohorts"])
        self.assertTrue(adv["tta_cv"]["passes_sealed_rodrigues"])


if __name__ == "__main__":
    unittest.main()
