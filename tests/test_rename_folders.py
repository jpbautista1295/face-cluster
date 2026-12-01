"""Tests for rename_folders.py.

The manifest must stay in step with the folders on disk, and a rename
onto an existing folder must never silently merge two people's photos.
"""

import csv
import io
import pathlib
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import rename_folders  # noqa: E402


class RenameFoldersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        for name in ("Person_000", "Person_001"):
            (self.tmp / name).mkdir()
            (self.tmp / name / "a.jpg").write_bytes(b"x")
        (self.tmp / "groups.csv").write_text(
            "image,group,bbox\n"
            "/photos/a.jpg,Person_000,1 2 3 4\n"
            "/photos/b.jpg,Person_001,5 6 7 8\n"
            "/photos/c.jpg,_NoFace,\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_cli(self, *args) -> tuple[int, str]:
        argv = ["rename_folders.py", str(self.tmp), *args]
        buf = io.StringIO()
        old = sys.argv
        sys.argv = argv
        try:
            with redirect_stdout(buf):
                rc = rename_folders.main()
        finally:
            sys.argv = old
        return rc, buf.getvalue()

    def groups(self) -> list[str]:
        with (self.tmp / "groups.csv").open() as fh:
            return [r["group"] for r in csv.DictReader(fh)]

    def test_renames_folder_and_updates_manifest(self):
        rc, _ = self.run_cli("Person_000=Firstname Lastname")
        self.assertEqual(rc, 0)
        self.assertTrue((self.tmp / "Firstname Lastname").is_dir())
        self.assertFalse((self.tmp / "Person_000").exists())
        self.assertEqual(self.groups(),
                         ["Firstname Lastname", "Person_001", "_NoFace"])

    def test_name_with_spaces_is_handled(self):
        self.run_cli("Person_000=Two Word Name")
        self.assertTrue((self.tmp / "Two Word Name").is_dir())

    def test_several_renames_at_once(self):
        self.run_cli("Person_000=First", "Person_001=Second")
        self.assertEqual(self.groups(), ["First", "Second", "_NoFace"])

    def test_dry_run_changes_nothing(self):
        rc, out = self.run_cli("Person_000=Someone", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("would rename", out)
        self.assertTrue((self.tmp / "Person_000").is_dir())
        self.assertEqual(self.groups(), ["Person_000", "Person_001", "_NoFace"])

    def test_collision_is_skipped_not_merged(self):
        (self.tmp / "Taken").mkdir()
        (self.tmp / "Taken" / "theirs.jpg").write_bytes(b"keep")

        rc, out = self.run_cli("Person_000=Taken")

        self.assertEqual(rc, 0)
        self.assertIn("destination exists", out)
        self.assertTrue((self.tmp / "Person_000").is_dir(),
                        "source must be left alone")
        self.assertEqual({p.name for p in (self.tmp / "Taken").iterdir()},
                         {"theirs.jpg"}, "no photos merged in")
        self.assertEqual(self.groups(),
                         ["Person_000", "Person_001", "_NoFace"])

    def test_missing_source_is_skipped(self):
        rc, out = self.run_cli("Person_999=Nobody")
        self.assertEqual(rc, 0)
        self.assertIn("not present", out)

    def test_untouched_rows_are_preserved_exactly(self):
        self.run_cli("Person_000=Renamed")
        with (self.tmp / "groups.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(rows[1], {"image": "/photos/b.jpg",
                                   "group": "Person_001",
                                   "bbox": "5 6 7 8"})
        self.assertEqual(rows[2], {"image": "/photos/c.jpg",
                                   "group": "_NoFace", "bbox": ""})

    def test_malformed_spec_is_rejected(self):
        rc, out = self.run_cli("Person_000")
        self.assertEqual(rc, 2)
        self.assertIn("OLD=NEW", out)

    def test_empty_new_name_is_rejected(self):
        rc, out = self.run_cli("Person_000=")
        self.assertEqual(rc, 2)
        self.assertIn("empty name", out)

    def test_works_without_a_manifest(self):
        (self.tmp / "groups.csv").unlink()
        rc, out = self.run_cli("Person_000=Someone")
        self.assertEqual(rc, 0)
        self.assertTrue((self.tmp / "Someone").is_dir())
        self.assertIn("no groups.csv", out)

    def test_bad_directory_is_an_error(self):
        argv = ["rename_folders.py", str(self.tmp / "nope"), "A=B"]
        buf = io.StringIO()
        old, sys.argv = sys.argv, argv
        try:
            with redirect_stdout(buf):
                rc = rename_folders.main()
        finally:
            sys.argv = old
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
