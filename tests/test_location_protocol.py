import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agar_checkpoint import location_protocol, save_json, read_json


class LocationProtocolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.saved = {"gpu": "Tesla T4", "config": {"epochs": 12},
                      "sources": {"git_commit": "a494a4c4a0dedbe5da034438921dab3d6c549c42"}}
        self.current = dict(self.saved, gpu="L4", sources={"git_commit": "new"})
        self.original = self.run_dir / "protocol.json"
        save_json(self.original, self.saved)

    def test_fresh_start_and_resume(self):
        remote = [self.original.name]
        lock = location_protocol(self.run_dir, self.current, remote)
        self.assertNotEqual(lock, self.original)
        save_json(lock, self.current)
        self.assertEqual(read_json(self.original), self.saved)
        remote.extend([lock.name, "epoch-001-receipt.json"])
        self.assertEqual(location_protocol(self.run_dir, self.current, remote), lock)
        with self.assertRaisesRegex(ValueError, "gpu"):
            location_protocol(self.run_dir, dict(self.current, gpu="other"), remote)

    def test_refuse_changes_and_partial_artifacts(self):
        remote = [self.original.name]
        with self.assertRaises(ValueError):
            location_protocol(self.run_dir, dict(self.current, config={"epochs": 13}), remote)
        with self.assertRaises(OSError):
            location_protocol(self.run_dir, self.current, [])
        with self.assertRaises(ValueError):
            location_protocol(self.run_dir, self.current, remote + ["epoch-001-state.pt"])
        (self.run_dir / "epoch-001-state.pt").touch()
        with self.assertRaises(ValueError):
            location_protocol(self.run_dir, self.current, remote)
