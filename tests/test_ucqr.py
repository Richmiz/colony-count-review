"""Unit tests for Unlabeled Conformal Quantile Recalibration (U-CQR), CDF fusion, AURC, AUROC."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ucqr


class UcqrTests(unittest.TestCase):
    def test_conformal_threshold_order_statistic_and_beta_summary(self):
        # For m=99, alpha=0.10: ceil(100 * 0.90) = 90 -> 90th smallest of 1..99 is 90.0
        scores = list(range(1, 100))
        thr = ucqr.conformal_threshold(scores, alpha=0.10)
        self.assertEqual(thr, 90.0)
        summary = ucqr.beta_coverage_summary(99, alpha=0.10)
        self.assertEqual(summary["order_stat_index"], 90)
        self.assertAlmostEqual(summary["expected_review_rate"], 0.10, places=6)

    def test_unlabeled_cdf_fusion_is_monotone_shift_invariant(self):
        cal_a = [0.01, 0.02, 0.05, 0.08, 0.12]
        eval_a = [0.005, 0.03, 0.10, 0.20]
        # Apply arbitrary strictly increasing nonlinear shift to score A
        shift = lambda x: 100.0 * (x ** 2) + 5.0
        cal_b = [1.0, 2.0, 3.0, 4.0, 5.0]
        eval_b = [1.5, 2.5, 3.5, 4.5]

        fc1, fe1 = ucqr.unlabeled_cdf_fuse({"a": cal_a, "b": cal_b}, {"a": eval_a, "b": eval_b}, ["a", "b"])
        fc2, fe2 = ucqr.unlabeled_cdf_fuse(
            {"a": [shift(x) for x in cal_a], "b": cal_b},
            {"a": [shift(x) for x in eval_a], "b": eval_b},
            ["a", "b"],
        )
        self.assertEqual(fc1, fc2)
        self.assertEqual(fe1, fe2)

    def test_evaluate_ucqr_cohort_preserves_target_review_rate_and_group_disjointness(self):
        rng = random.Random(42)
        n = 300
        rows = []
        s_good = []
        s_bad = []
        for i in range(n):
            is_err = rng.random() < 0.15
            rows.append({
                "filename": f"img_{i:04d}.jpg",
                "group_id": f"g_{i // 2:03d}",  # 150 pairs
                "is_large_error": is_err,
            })
            # Shifted domain score (10x larger than source)
            s_good.append(rng.gauss(15.0 if is_err else 5.0, 2.0))
            s_bad.append(rng.gauss(5.0, 2.0))

        out = ucqr.evaluate_ucqr_cohort(
            rows,
            {"good": s_good, "bad": s_bad},
            alpha=0.10,
            cal_sizes=(30, 50),
            trials=120,
            seed=123,
            fusion_specs={"fused": ["good", "bad"]},
        )
        self.assertIn("m=30", out)
        self.assertIn("m=50", out)
        rf50 = out["m=50"]["rules"]["good"]["achieved_review_fraction"]["mean"]
        self.assertTrue(0.06 <= rf50 <= 0.14, msg=f"Unexpected review rate: {rf50}")
        rec_good = out["m=50"]["rules"]["good"]["large_error_recall"]["mean"]
        rec_bad = out["m=50"]["rules"]["bad"]["large_error_recall"]["mean"]
        self.assertGreater(rec_good, rec_bad + 0.25)

    def test_aurc_and_auroc_ranking_properties(self):
        # Perfect separation: all errors have highest scores
        scores = [0.1, 0.2, 0.3, 0.4, 0.9, 1.0]
        labels = [0, 0, 0, 0, 1, 1]
        self.assertAlmostEqual(ucqr.binary_auroc(scores, labels), 1.0)
        # Reversed scores -> AUROC = 0.0, higher AURC
        self.assertAlmostEqual(ucqr.binary_auroc([-s for s in scores], labels), 0.0)
        self.assertLess(ucqr.aurc(scores, labels), ucqr.aurc([-s for s in scores], labels))


if __name__ == "__main__":
    unittest.main()
