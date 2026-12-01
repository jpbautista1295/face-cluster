"""Tests for match_labels.py helpers.

`is_label` decides which folders become identities. A mistake there
invents people out of bookkeeping folders -- notably `Person_000`, which
gets promoted into reference directories by promote.py and must never be
read back as somebody's name.

`iou` is how a manifest row is tied to the right face in a photo holding
several people; if it were wrong, group photos would be matched against
a bystander's face.
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import match_labels as ml  # noqa: E402


class IsLabelTest(unittest.TestCase):
    def test_person_names_are_labels(self):
        for name in ("Ada Lovelace", "Grace Hopper", "Turing", "Jean Bartik"):
            self.assertTrue(ml.is_label(name), name)

    def test_cluster_buckets_are_not_labels(self):
        for name in ("Cluster_1", "Cluster_10", "cluster_2", "CLUSTER_3"):
            self.assertFalse(ml.is_label(name), name)

    def test_no_face_buckets_are_not_labels(self):
        for name in ("No_Face_Or_Outlier", "no_face", "NoFace"):
            self.assertFalse(ml.is_label(name), name)

    def test_person_numbered_folders_are_not_labels(self):
        # These are unnamed clusters. promote.py moves them into reference
        # roots, so treating them as identities would fabricate a person
        # called "Person_000" and match other clusters against it.
        for name in ("Person_000", "Person_014", "person_1", "PERSON_2"):
            self.assertFalse(ml.is_label(name), name)

    def test_underscore_and_dot_buckets_are_not_labels(self):
        for name in ("_NoFace", "_Unmatched", "_people", ".git", ".cache"):
            self.assertFalse(ml.is_label(name), name)

    def test_a_person_whose_name_merely_starts_with_person(self):
        # "Personal" is not the "person_" prefix, so it stays a label.
        self.assertTrue(ml.is_label("Personal Collection"))


class IouTest(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertEqual(ml.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjoint_boxes(self):
        self.assertEqual(ml.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_touching_edges_do_not_overlap(self):
        self.assertEqual(ml.iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)

    def test_half_overlap(self):
        # Two 10x10 boxes offset by 5 in x: intersection 50, union 150.
        self.assertAlmostEqual(ml.iou((0, 0, 10, 10), (5, 0, 15, 10)),
                               50 / 150)

    def test_contained_box(self):
        # 5x5 inside 10x10: intersection 25, union 100.
        self.assertAlmostEqual(ml.iou((0, 0, 10, 10), (0, 0, 5, 5)), 25 / 100)

    def test_is_symmetric(self):
        a, b = (0, 0, 10, 10), (3, 4, 12, 14)
        self.assertAlmostEqual(ml.iou(a, b), ml.iou(b, a))

    def test_picks_the_right_face_among_several(self):
        # The behaviour that matters: given a manifest bbox, the best-IoU
        # candidate is the intended face, not a bystander.
        recorded = (100, 100, 150, 160)
        candidates = [
            (10, 10, 60, 70),        # someone else, far left
            (102, 98, 152, 158),     # the intended face, slightly shifted
            (300, 200, 340, 250),    # another bystander
        ]
        best = max(candidates, key=lambda c: ml.iou(c, recorded))
        self.assertEqual(best, (102, 98, 152, 158))


if __name__ == "__main__":
    unittest.main()
