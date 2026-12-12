import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.drive_preflight import preflight


class DrivePreflightTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_verified_restore(self):
        first = preflight("write", self.root, "run", "first")
        second = preflight("restore", self.root, "run", "second")
        self.assertEqual(second["status"], "restore_verified")
        self.assertEqual(first["payload"], second["payload"])
        self.assertTrue((self.root / "preflight/run/restore-second.json").exists())

    def test_rejects_corrupted_payload(self):
        preflight("write", self.root, "run", "first")
        payload = self.root / "preflight/run/synthetic.bin"
        payload.write_bytes(b"x" * payload.stat().st_size)
        with self.assertRaisesRegex(ValueError, "do not match"):
            preflight("restore", self.root, "run", "second")
        self.assertFalse((payload.parent / "restore-second.json").exists())

    def test_rejects_same_session_or_changed_commit(self):
        preflight("write", self.root, "run", "first", "a" * 40)
        with self.assertRaisesRegex(ValueError, "separate session"):
            preflight("restore", self.root, "run", "first", "a" * 40)
        with self.assertRaisesRegex(ValueError, "original source"):
            preflight("restore", self.root, "run", "second", "b" * 40)

    def test_failed_verification_leaves_no_receipt(self):
        with patch("scripts.drive_preflight.fingerprint", return_value={"size": 0, "sha256": "wrong"}):
            with self.assertRaisesRegex(ValueError, "read-back"):
                preflight("write", self.root, "run", "first")
        self.assertFalse((self.root / "preflight/run/receipt.json").exists())

    def test_keeps_original_and_rejects_unsafe_names(self):
        preflight("write", self.root, "run", "first")
        with self.assertRaises(FileExistsError):
            preflight("write", self.root, "run", "second")
        with self.assertRaisesRegex(ValueError, "simple names"):
            preflight("write", self.root, "../run", "second")
