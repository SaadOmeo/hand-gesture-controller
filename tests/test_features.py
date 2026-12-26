"""Tests for landmark normalisation and finger-state helpers.

Run with:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.features import FEATURE_DIM, fingers_up, normalize_landmarks  # noqa: E402
from src.synthetic import build_template, generate_dataset  # noqa: E402


class TestNormalizeLandmarks(unittest.TestCase):
    def test_output_shape_is_63(self):
        feats = normalize_landmarks(build_template("open_palm"))
        self.assertEqual(feats.shape, (FEATURE_DIM,))
        self.assertEqual(FEATURE_DIM, 63)

    def test_translation_invariance(self):
        pts = build_template("victory")
        shifted = [(x + 0.37, y - 0.21, z) for x, y, z in pts]
        np.testing.assert_allclose(
            normalize_landmarks(pts), normalize_landmarks(shifted), atol=1e-6
        )

    def test_scale_invariance(self):
        pts = build_template("point")
        wx, wy, wz = pts[0]
        scaled = [(wx + (x - wx) * 3.0, wy + (y - wy) * 3.0, wz + (z - wz) * 3.0)
                  for x, y, z in pts]
        np.testing.assert_allclose(
            normalize_landmarks(pts), normalize_landmarks(scaled), atol=1e-6
        )

    def test_wrist_is_origin(self):
        feats = normalize_landmarks(build_template("open_palm"))
        np.testing.assert_allclose(feats[:3], [0, 0, 0], atol=1e-6)

    def test_rejects_wrong_landmark_count(self):
        with self.assertRaises(ValueError):
            normalize_landmarks([(0.1, 0.2, 0.0)] * 5)


class TestFingerStates(unittest.TestCase):
    def test_open_palm_all_fingers_up(self):
        up = fingers_up(build_template("open_palm"))
        for finger in ("index", "middle", "ring", "pinky"):
            self.assertIn(finger, up)

    def test_fist_no_fingers_up(self):
        self.assertEqual(fingers_up(build_template("fist")), [])

    def test_point_only_index_up(self):
        self.assertEqual(fingers_up(build_template("point")), ["index"])

    def test_iloveyou_thumb_index_pinky_up(self):
        self.assertEqual(
            fingers_up(build_template("iloveyou")), ["index", "pinky", "thumb"]
        )

    def test_finger_gun_index_and_thumb_up(self):
        self.assertEqual(fingers_up(build_template("finger_gun")), ["index", "thumb"])


class TestSyntheticData(unittest.TestCase):
    def test_generate_dataset_shape_and_classes(self):
        X, labels = generate_dataset(samples_per_class=5, seed=0)
        self.assertEqual(X.shape, (45, FEATURE_DIM))  # 9 gestures x 5
        self.assertEqual(set(labels), {
            "open_palm", "fist", "point", "victory",
            "thumbs_up", "thumbs_down", "three_fingers",
            "iloveyou", "finger_gun",
        })


if __name__ == "__main__":
    unittest.main()
