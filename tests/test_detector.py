"""Smoke test: HandDetector initialises and handles an empty frame.

Skipped automatically when MediaPipe or the model file is unavailable
(e.g. in a minimal CI environment) -- the webcam pipeline itself is
exercised by `python main.py --dry-run` on a real laptop.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestHandDetector(unittest.TestCase):
    def test_blank_frame_returns_none(self):
        try:
            import numpy as np

            from src.hand_detector import HandDetector
        except ImportError as exc:
            self.skipTest(f"optional dependency missing: {exc}")

        model = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
        if not model.exists():
            self.skipTest("hand_landmarker.task not downloaded (run scripts/download_model.py)")

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandDetector(auto_download=False) as detector:
            self.assertIn(detector.backend, ("tasks", "legacy"))
            self.assertIsNone(detector.find_hands(blank))


if __name__ == "__main__":
    unittest.main()
