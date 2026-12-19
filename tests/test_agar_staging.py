import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_agar_development as staging


class AgarStagingTest(unittest.TestCase):
    def test_resume_verifies_all_images_and_receipts(self):
        shard = {"path": "data/bright/train-00000-of-00001.parquet", "lfs": {"oid": "fixture"}}
        original = b"original fixture image"
        selected = {"1.jpg": hashlib.sha256(original).hexdigest()}
        plan = {"manifest": {"sha256": "fixture"}}

        def download(_, archive):
            archive.write_bytes(b"temporary fixture archive")

        def extract(_, __, output):
            (output / "images" / "agar-1.jpg").write_bytes(original)
            return ["1.jpg"]

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with patch.object(staging, "fetch_archive", side_effect=download) as mocked:
                with patch.object(staging, "extract", side_effect=extract):
                    result = staging.stage(output, selected, [shard], plan, "fixture-code")
                    self.assertEqual(result["status"], "staged_verified")
                    self.assertEqual(result["staged_images"], 1)
                    self.assertEqual(list((output / "tmp").iterdir()), [])
                    self.assertEqual(result, staging.stage(output, selected, [shard], plan, "fixture-code"))
                    mocked.assert_called_once()
                    (output / "images" / "agar-1.jpg").write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "unverified staged image"):
                        staging.stage(output, selected, [shard], plan, "fixture-code")

    def test_missing_image_does_not_issue_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with self.assertRaisesRegex(ValueError, "1 images missing"):
                staging.stage(output, {"1.jpg": "fixture"}, [], {"manifest": "fixture"}, "fixture-code")
            self.assertFalse((output / "complete.json").exists())
