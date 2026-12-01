"""Tests for flatten.py -- the only script that deletes photos.

The safety property under test: a loose original is removed only when
another hardlink to the same inode survives. If nothing else points at
the data, the file must be kept even though that leaves the layout
untidy. Getting this wrong destroys photos, so it is tested directly
rather than inferred.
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

import flatten  # noqa: E402


class FlattenTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.base = self.tmp / "photos"
        self.people = self.base / "_people"
        self.people.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, name: str, data: bytes = b"\xff\xd8jpeg-bytes") -> pathlib.Path:
        p = self.base / name
        p.write_bytes(data)
        return p

    def group(self, name: str, *files: pathlib.Path) -> pathlib.Path:
        d = self.people / name
        d.mkdir(exist_ok=True)
        for f in files:
            os.link(f, d / f.name)
        return d

    def run_flatten(self) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = flatten.main(str(self.base))
        self.assertEqual(rc, 0)
        return buf.getvalue()

    # --- the safety property ------------------------------------------

    def test_deletes_loose_copy_when_a_hardlink_survives(self):
        a = self.make("a.jpg")
        self.group("Person_000", a)
        self.run_flatten()

        self.assertFalse((self.base / "a.jpg").exists(),
                         "loose copy should be gone")
        kept = self.base / "Person_000" / "a.jpg"
        self.assertTrue(kept.exists(), "the grouped link must survive")
        self.assertEqual(kept.read_bytes(), b"\xff\xd8jpeg-bytes",
                         "file data must be intact")

    def test_keeps_loose_file_with_no_surviving_link(self):
        # An image no group references: deleting it would lose the data.
        orphan = self.make("orphan.jpg", b"only-copy")
        linked = self.make("linked.jpg")
        self.group("Person_000", linked)

        out = self.run_flatten()

        self.assertTrue(orphan.exists(),
                        "a file with no other link must NOT be deleted")
        self.assertEqual(orphan.read_bytes(), b"only-copy")
        self.assertIn("KEPT", out)
        self.assertFalse((self.base / "linked.jpg").exists())

    def test_no_image_data_is_ever_lost(self):
        names = [f"img{i}.jpg" for i in range(10)]
        files = [self.make(n, f"data-{n}".encode()) for n in names]
        self.group("Person_000", *files[:4])
        self.group("Person_001", *files[4:])
        before = {p.stat().st_ino for p in files}

        self.run_flatten()

        after = set()
        for d in self.base.iterdir():
            if d.is_dir():
                # Images only: the folders also hold a .face-cluster-output
                # marker, which is not photo data.
                after |= {p.stat().st_ino for p in d.iterdir()
                          if p.is_file() and p.suffix.lower() in flatten.EXT}
        self.assertEqual(before, after, "every inode must still be reachable")

    def test_group_photo_kept_in_every_person_folder(self):
        shared = self.make("both.jpg")
        self.group("Person_000", shared)
        self.group("Person_001", shared)

        self.run_flatten()

        self.assertTrue((self.base / "Person_000" / "both.jpg").exists())
        self.assertTrue((self.base / "Person_001" / "both.jpg").exists())
        self.assertFalse((self.base / "both.jpg").exists())

    # --- layout -------------------------------------------------------

    def test_moves_groups_up_and_removes_wrapper(self):
        a = self.make("a.jpg")
        self.group("Person_000", a)
        self.group("_NoFace")
        (self.people / "groups.csv").write_text("image,group,bbox\n")

        self.run_flatten()

        self.assertFalse(self.people.exists(), "_people should be removed")
        self.assertTrue((self.base / "Person_000").is_dir())
        self.assertTrue((self.base / "_NoFace").is_dir())
        self.assertTrue((self.base / "groups.csv").is_file(),
                        "manifest should be preserved one level up")

    def test_marker_written_so_rerun_skips_output(self):
        a = self.make("a.jpg")
        self.group("Person_000", a)
        self.run_flatten()
        self.assertTrue((self.base / "Person_000" / flatten.MARKER).exists())

    def test_existing_top_level_name_is_not_clobbered(self):
        a = self.make("a.jpg")
        self.group("Person_000", a)
        clash = self.base / "Person_000"
        clash.mkdir()
        (clash / "pre-existing.jpg").write_bytes(b"do-not-lose-me")

        out = self.run_flatten()

        self.assertIn("SKIP", out)
        self.assertEqual((clash / "pre-existing.jpg").read_bytes(),
                         b"do-not-lose-me")

    def test_missing_people_dir_is_an_error_not_a_crash(self):
        shutil.rmtree(self.people)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = flatten.main(str(self.base))
        self.assertEqual(rc, 2)
        self.assertIn("not a directory", buf.getvalue())

    def test_non_images_are_left_alone(self):
        a = self.make("a.jpg")
        self.group("Person_000", a)
        notes = self.base / "notes.txt"
        notes.write_text("keep me")

        self.run_flatten()

        self.assertTrue(notes.exists(), "non-image files must be untouched")


if __name__ == "__main__":
    unittest.main()
