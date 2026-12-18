import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import numpy as np
    from PIL import Image
    from finalize_dataset_splits import assign, fingerprint, key, similar_pairs
    from audit_dataset_images import digest, inspect_image
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "Install requirements-splits.txt for split tests")
class SplitFinalizationTests(unittest.TestCase):
    def test_related_images_and_exact_copies(self):
        generator = np.random.default_rng(4)
        pixels = generator.integers(10, 230, size=(128, 128), dtype=np.uint8)

        def image_record(name, values):
            data = io.BytesIO()
            Image.fromarray(values).save(data, format="PNG")
            raw = data.getvalue()
            return {"dataset": "agar", **fingerprint(raw, name, {name: inspect_image(raw, name)})}

        rows = [image_record("a", pixels), image_record("b", pixels),
                image_record("c", pixels[:, ::-1]), image_record("d", generator.integers(0, 256, (128, 128), dtype=np.uint8))]
        pairs, coarse = similar_pairs(rows)
        self.assertEqual({(p["a"], p["b"]) for p in pairs}, {(0, 2), (1, 2)})
        self.assertEqual(coarse, sum((int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= 4
                                    for i, a in enumerate(rows) for b in rows[:i] if a["sha256"] != b["sha256"]))

    def test_groups_cannot_leak_between_roles(self):
        def agar(name, part, count="5"):
            return {"filename": name, "countability": "countable", "reference_count": count, "publisher_split": part}

        tables = {"agar": [agar("copy", "train"), agar("original", "val"), agar("near", "train"),
                            agar("conflict1", "train", "4"), agar("conflict2", "val", "8"), agar("cross", "train")],
                  "du": [{"filename": "d1", "isolate_id": "42", "reference_count": "12"},
                         {"filename": "d2", "isolate_id": "42", "reference_count": "10"}],
                  "adbc": [{"filename": "x", "metadata_agreement": "True", "reference_count": "5"}]}
        rows = [{"dataset": dataset, "filename": r["filename"], "sha256": digest(r["filename"].encode())}
                for dataset, members in tables.items() for r in members]
        rows[1]["sha256"] = rows[0]["sha256"]
        rows[4]["sha256"] = rows[3]["sha256"]
        manifest = {key(r): r for r in assign(tables, rows, [{"a": 1, "b": 2}, {"a": 5, "b": 8}])}
        self.assertEqual(manifest["agar:copy"]["reason"], "exact_duplicate_copy")
        self.assertIn(manifest["agar:original"]["role"], {"agar_calibration", "agar_model_selection"})
        self.assertEqual(manifest["agar:near"]["reason"], "similarity_group_spans_publisher_train_validation")
        self.assertEqual(manifest["agar:cross"]["role"], "excluded")
        self.assertEqual(manifest["adbc:x"]["role"], "excluded")
        self.assertEqual(manifest["agar:conflict1"]["role"], "excluded")
        self.assertEqual(manifest["agar:conflict2"]["role"], "excluded")
        self.assertEqual(manifest["du:d1"]["group_id"], manifest["du:d2"]["group_id"])
        self.assertEqual(manifest["du:d1"]["role"], "du_external_test")
