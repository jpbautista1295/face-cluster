"""Tests for promote.py.

Promoting must preserve inodes -- the folders hold hardlinks, so a move
that copied instead would double disk use and break the link
relationship flatten.py relies on. The wrapper may only be removed once
it is genuinely empty.
"""

import io
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import promote  # noqa: E402


class PromoteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.parent = self.tmp / "collection"
        self.wrapper = self.parent / "Cluster_2"
        self.wrapper.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def group(self, name: str, *files: str) -> pathlib.Path:
        d = self.wrapper / name
        d.mkdir(exist_ok=True)
        for f in files:
            (d / f).write_bytes(f.encode())
        return d

    def run_promote(self) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = promote.main(str(self.wrapper))
        return rc, buf.getvalue()

    def test_moves_folders_to_parent_and_removes_wrapper(self):
        self.group("Person_000", "a.jpg")
        self.group("Person_001", "b.jpg")

        rc, _ = self.run_promote()

        self.assertEqual(rc, 0)
        self.assertTrue((self.parent / "Person_000" / "a.jpg").is_file())
        self.assertTrue((self.parent / "Person_001" / "b.jpg").is_file())
        self.assertFalse(self.wrapper.exists(), "wrapper should be gone")

    def test_inodes_are_preserved(self):
        d = self.group("Person_000", "a.jpg")
        before = (d / "a.jpg").stat().st_ino

        self.run_promote()

        after = (self.parent / "Person_000" / "a.jpg").stat().st_ino
        self.assertEqual(before, after,
                         "a move must not copy; hardlinks would break")

    def test_hardlink_relationship_survives(self):
        original = self.parent / "original.jpg"
        original.write_bytes(b"shared")
        d = self.wrapper / "Person_000"
        d.mkdir()
        os.link(original, d / "original.jpg")

        self.run_promote()

        self.assertEqual(original.stat().st_ino,
                         (self.parent / "Person_000" / "original.jpg").stat().st_ino)

    def test_manifest_is_moved_up(self):
        self.group("Person_000", "a.jpg")
        (self.wrapper / "groups.csv").write_text("image,group,bbox\n")

        self.run_promote()

        self.assertTrue((self.parent / "groups.csv").is_file())

    def test_existing_manifest_in_parent_is_not_overwritten(self):
        self.group("Person_000", "a.jpg")
        (self.wrapper / "groups.csv").write_text("new\n")
        (self.parent / "groups.csv").write_text("original\n")

        rc, out = self.run_promote()

        self.assertEqual((self.parent / "groups.csv").read_text(), "original\n")
        self.assertIn("already exists", out)

    def test_name_collision_leaves_wrapper_in_place(self):
        self.group("Person_000", "a.jpg")
        (self.parent / "Person_000").mkdir()
        (self.parent / "Person_000" / "theirs.jpg").write_bytes(b"keep")

        rc, out = self.run_promote()

        self.assertIn("SKIP", out)
        self.assertTrue(self.wrapper.exists(),
                        "wrapper must stay while it still holds data")
        self.assertTrue((self.wrapper / "Person_000" / "a.jpg").is_file())
        self.assertEqual((self.parent / "Person_000" / "theirs.jpg").read_bytes(),
                         b"keep")

    def test_reports_no_loss(self):
        self.group("Person_000", "a.jpg", "b.jpg")
        self.group("Person_001", "c.jpg")

        rc, out = self.run_promote()

        self.assertEqual(rc, 0)
        self.assertIn("lost: 0", out)


if __name__ == "__main__":
    unittest.main()
