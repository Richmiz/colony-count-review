"""Unit tests for Rodrigues et al. (Figshare 20109377 v2) metadata-only audit parser."""

import csv
import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_rodrigues_manifest as arm


class RodriguesAuditTests(unittest.TestCase):
    def test_parses_standard_species_and_counts(self):
        r1 = arm.parse_rodrigues_entry("Petri_plates/IMG_7709ecoli_T4_10^-8_16.JPG")
        self.assertTrue(r1["eligible"])
        self.assertEqual(r1["species"], "E. coli")
        self.assertEqual(r1["reference_count"], 16)

        r2 = arm.parse_rodrigues_entry("Petri_plates/IMG_7778paureginosa_T4_10^-4_2.JPG")
        self.assertTrue(r2["eligible"])
        self.assertEqual(r2["species"], "P. aeruginosa")
        self.assertEqual(r2["reference_count"], 2)

        r3 = arm.parse_rodrigues_entry("Petri_plates/IMG_7982saureus_93.JPG")
        self.assertTrue(r3["eligible"])
        self.assertEqual(r3["species"], "S. aureus")
        self.assertEqual(r3["reference_count"], 93)

    def test_excludes_tntc_and_ambiguous_flags(self):
        cases = [
            ("Petri_plates/IMG_7708ecoli_T4_10^-5__300.JPG", "censored_tntc_double_underscore_300"),
            ("Petri_plates/IMG_7744ecoli_T5_10^-6_300.JPG", "censored_tntc_300"),
            ("Petri_plates/IMG_7989saureus_300.JPG", "censored_tntc_300"),
            ("Petri_plates/IMG_8164saureus_dplaca_10^-5__300_ESTRAGADAS.JPG", "damaged_plate_flag_estragadas"),
            ("Petri_plates/IMG_8237saureus_dplaca_10^-5_352_contar de novo.JPG", "recount_flag_contar_de_novo"),
            ("Petri_plates/IMG_9228ecoli_dplaca_10^-7_8_naop.JPG", "non_plate_flag_naop"),
            ("Petri_plates/IMG_7845paureginosa_T0_10^-7_5_c.JPG", "ambiguous_suffix_c"),
            ("Petri_plates/IMG_7778paureginosa_T4_10^-4__2.JPG", "ambiguous_double_underscore_count"),
        ]
        for member, expected_reason in cases:
            row = arm.parse_rodrigues_entry(member)
            self.assertFalse(row["eligible"], msg=f"Should exclude {member}")
            self.assertEqual(row["exclusion_reason"], expected_reason)

    def test_exact_byte_duplicate_conflict_excludes_both(self):
        entries = [
            ("Petri_plates/IMG_8879ecoli_dplaca_10^-5_300.JPG", 12345, 999),
            ("Petri_plates/IMG_8879paeruginosa_dplaca_10^-6_64.JPG", 12345, 999),
            ("Petri_plates/IMG_7709ecoli_T4_10^-8_16.JPG", 54321, 111),
        ]
        rows = arm.build_manifest(entries)
        by_name = {r["filename"]: r for r in rows}
        self.assertFalse(by_name["IMG_8879ecoli_dplaca_10^-5_300.JPG"]["eligible"])
        self.assertFalse(by_name["IMG_8879paeruginosa_dplaca_10^-6_64.JPG"]["eligible"])
        self.assertEqual(
            by_name["IMG_8879paeruginosa_dplaca_10^-6_64.JPG"]["exclusion_reason"],
            "exact_byte_duplicate_label_conflict",
        )
        self.assertTrue(by_name["IMG_7709ecoli_T4_10^-8_16.JPG"]["eligible"])

    def test_frozen_manifest_exists_and_matches_expected_counts(self):
        manifest = Path(__file__).resolve().parents[1] / "configs" / "rodrigues-manifest-v1.csv"
        self.assertTrue(manifest.is_file())
        with manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1252)
        eligible = [r for r in rows if r["eligible"] == "True"]
        self.assertEqual(len(eligible), 913)
        self.assertEqual(
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "1f96bfb0186c97f0aa52fe8a25d1510736571740f88738fa2fcf9316e788fd08",
        )


if __name__ == "__main__":
    unittest.main()
