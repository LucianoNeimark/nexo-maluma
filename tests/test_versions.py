import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from nexo.versions import commit, latest


class VersionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "versions"

    def test_sequence_and_replay(self):
        root = self.root
        self.assertEqual(latest(root, "a"), (0, None))
        with self.assertRaises(ValueError):
            commit(root, "a", 2, b"x")
        path = commit(root, "a", 1, b"one")
        self.assertEqual(path.read_bytes(), b"one")
        self.assertEqual(path.name, "adapter.safetensors")
        info = json.loads((path.parent / "manifest.json").read_bytes())
        self.assertEqual(info["sha256"], hashlib.sha256(b"one").hexdigest())
        commit(root, "a", 2, b"two")
        self.assertEqual(commit(root, "a", 1, b"one"), path)
        for args in [("a", 1, b"other"), ("a", 4, b"x"), ("b", 3, b"x"),
                     ("a", 3, b""), ("a", False, b"x"), ("", 3, b"x")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                commit(root, *args)
        with self.assertRaises(ValueError):
            latest(root, "b")
        self.assertEqual(latest(root, "a"), (2, b"two"))

    def test_tampering_and_gaps(self):
        for kind in ("payload", "metadata", "missing", "gap", "link"):
            with self.subTest(kind=kind):
                root = self.root / kind
                first = commit(root, "a", 1, b"one")
                second = commit(root, "a", 2, b"two")
                if kind == "payload":
                    first.write_bytes(b"bad")
                elif kind == "metadata":
                    (second.parent / "manifest.json").write_bytes(b"{")
                elif kind == "missing":
                    second.unlink()
                elif kind == "gap":
                    second.parent.rename(root / "step-00000003")
                else:
                    second.unlink()
                    second.symlink_to(first)
                with self.assertRaises(ValueError):
                    latest(root, "a")
                with self.assertRaises(ValueError):
                    commit(root, "a", 3, b"three")

    def test_interrupted_publish(self):
        root = self.root
        commit(root, "a", 1, b"one")
        with patch.object(Path, "rename", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                commit(root, "a", 2, b"two")
        (root / ".pending-orphan").mkdir()
        self.assertEqual(latest(root, "a"), (1, b"one"))
        commit(root, "a", 2, b"two")
        self.assertEqual(latest(root, "a"), (2, b"two"))
