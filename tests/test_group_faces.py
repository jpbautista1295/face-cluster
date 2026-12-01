"""Tests for group_faces.py helpers that need no model or GPU.

Covers the file-selection and cache-key logic, since a wrong cache key
silently serves stale results when detection parameters change, and a
wrong file walk either misses photos or re-ingests previous output.
"""

import os
import pathlib
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import group_faces as gf  # noqa: E402


class FindImagesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def touch(self, rel: str) -> pathlib.Path:
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return p

    def test_picks_up_supported_extensions_only(self):
        for name in ("a.jpg", "b.jpeg", "c.png", "d.webp", "e.bmp"):
            self.touch(name)
        self.touch("notes.txt")
        self.touch("movie.mp4")

        found = {p.name for p in gf.find_images(self.tmp, recursive=False)}

        self.assertEqual(found, {"a.jpg", "b.jpeg", "c.png", "d.webp", "e.bmp"})

    def test_extension_matching_is_case_insensitive(self):
        self.touch("UPPER.JPG")
        self.touch("Mixed.JpEg")
        found = {p.name for p in gf.find_images(self.tmp, recursive=False)}
        self.assertEqual(found, {"UPPER.JPG", "Mixed.JpEg"})

    def test_non_recursive_ignores_subdirectories(self):
        self.touch("top.jpg")
        self.touch("sub/nested.jpg")
        found = {p.name for p in gf.find_images(self.tmp, recursive=False)}
        self.assertEqual(found, {"top.jpg"})

    def test_recursive_includes_subdirectories(self):
        self.touch("top.jpg")
        self.touch("sub/nested.jpg")
        found = {p.name for p in gf.find_images(self.tmp, recursive=True)}
        self.assertEqual(found, {"top.jpg", "nested.jpg"})

    def test_previous_output_is_not_re_ingested(self):
        # A folder carrying the marker is our own output from a past run.
        self.touch("new.jpg")
        self.touch("Person_000/already-grouped.jpg")
        (self.tmp / "Person_000" / gf.OUTPUT_MARKER).write_bytes(b"")

        found = {p.name for p in gf.find_images(self.tmp, recursive=True)}

        self.assertEqual(found, {"new.jpg"})

    def test_results_are_sorted(self):
        for name in ("c.jpg", "a.jpg", "b.jpg"):
            self.touch(name)
        names = [p.name for p in gf.find_images(self.tmp, recursive=False)]
        self.assertEqual(names, sorted(names))


class CacheKeyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.p = self.tmp / "a.jpg"
        self.p.write_bytes(b"hello")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_same_file_and_params_gives_same_key(self):
        self.assertEqual(gf.cache_key(self.p, 320, 40),
                         gf.cache_key(self.p, 320, 40))

    def test_det_size_change_invalidates(self):
        # Different det_size finds different faces, so the cached result
        # must not be reused.
        self.assertNotEqual(gf.cache_key(self.p, 320, 40),
                            gf.cache_key(self.p, 640, 40))

    def test_min_face_change_invalidates(self):
        self.assertNotEqual(gf.cache_key(self.p, 320, 40),
                            gf.cache_key(self.p, 320, 80))

    def test_content_change_invalidates(self):
        before = gf.cache_key(self.p, 320, 40)
        self.p.write_bytes(b"different length content")
        os.utime(self.p, (1, 1))
        self.assertNotEqual(before, gf.cache_key(self.p, 320, 40))


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.src = self.tmp / "src.jpg"
        self.src.write_bytes(b"payload")
        self.dst_dir = self.tmp / "out"
        self.dst_dir.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hardlink_shares_the_inode(self):
        dest = self.dst_dir / "src.jpg"
        used = gf.place(self.src, dest, "hardlink")
        self.assertEqual(used, "hardlink")
        self.assertEqual(self.src.stat().st_ino, dest.stat().st_ino)

    def test_copy_does_not_share_the_inode(self):
        dest = self.dst_dir / "src.jpg"
        used = gf.place(self.src, dest, "copy")
        self.assertEqual(used, "copy")
        self.assertNotEqual(self.src.stat().st_ino, dest.stat().st_ino)
        self.assertEqual(dest.read_bytes(), b"payload")

    def test_symlink_resolves_to_the_source(self):
        dest = self.dst_dir / "src.jpg"
        used = gf.place(self.src, dest, "symlink")
        self.assertEqual(used, "symlink")
        self.assertTrue(dest.is_symlink())
        self.assertEqual(dest.resolve(), self.src.resolve())

    def test_existing_destination_is_reported_not_overwritten(self):
        dest = self.dst_dir / "src.jpg"
        dest.write_bytes(b"already here")
        used = gf.place(self.src, dest, "hardlink")
        self.assertEqual(used, "exists")
        self.assertEqual(dest.read_bytes(), b"already here")


class UniqueDestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_free_name_is_used_as_is(self):
        self.assertEqual(gf.unique_dest(self.tmp, "a.jpg"), self.tmp / "a.jpg")

    def test_collision_gets_a_suffix_preserving_extension(self):
        (self.tmp / "a.jpg").write_bytes(b"x")
        got = gf.unique_dest(self.tmp, "a.jpg")
        self.assertEqual(got.name, "a__2.jpg")

    def test_repeated_collisions_keep_counting(self):
        (self.tmp / "a.jpg").write_bytes(b"x")
        (self.tmp / "a__2.jpg").write_bytes(b"x")
        self.assertEqual(gf.unique_dest(self.tmp, "a.jpg").name, "a__3.jpg")


class HumanTest(unittest.TestCase):
    def test_seconds_below_a_minute(self):
        self.assertEqual(gf.human(42), "42s")

    def test_minutes_above_a_minute(self):
        self.assertEqual(gf.human(90), "1.5 min")


if __name__ == "__main__":
    unittest.main()
