"""Rule-based recogniser tests (the real-hand fallback engine)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import thumb_direction  # noqa: E402
from src.gestures import LABELS  # noqa: E402
from src.rules import rule_based_gesture  # noqa: E402
from src.synthetic import build_template  # noqa: E402


class TestRuleBasedGesture(unittest.TestCase):
    def test_every_template_maps_to_its_own_gesture(self):
        for gesture in LABELS.values():
            with self.subTest(gesture=gesture):
                self.assertEqual(rule_based_gesture(build_template(gesture)), gesture)

    def test_thumb_direction(self):
        self.assertEqual(thumb_direction(build_template("thumbs_up")), "up")
        self.assertEqual(thumb_direction(build_template("thumbs_down")), "down")
        self.assertEqual(thumb_direction(build_template("finger_gun")), "sideways")

    def test_unknown_pose_returns_none(self):
        # only the pinky up is not one of our gestures
        pts = build_template("fist")
        pts[20] = (0.68, 0.37, 0.0)  # pinky tip high, everything else folded
        pts[19] = (0.67, 0.45, 0.0)
        pts[18] = (0.66, 0.53, 0.0)
        self.assertIsNone(rule_based_gesture(pts))


if __name__ == "__main__":
    unittest.main()
