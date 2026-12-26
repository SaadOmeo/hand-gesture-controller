"""Controller tests using a fake pyautogui -- no real mouse is touched."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.controller import GestureController  # noqa: E402
from src.synthetic import build_template  # noqa: E402


class FakePyAutoGUI:
    def __init__(self):
        self.calls = []

    def size(self):
        return (1920, 1080)

    def moveTo(self, x, y):
        self.calls.append(("moveTo", x, y))

    def click(self, button="left"):
        self.calls.append(("click", button))

    def press(self, key):
        self.calls.append(("press", key))

    def scroll(self, clicks):
        self.calls.append(("scroll", clicks))

    def doubleClick(self):
        self.calls.append(("doubleClick",))

    def mouseDown(self):
        self.calls.append(("mouseDown",))

    def mouseUp(self):
        self.calls.append(("mouseUp",))


class TestGestureController(unittest.TestCase):
    def setUp(self):
        self.fake = FakePyAutoGUI()
        self.ctrl = GestureController(dry_run=False, cooldown=10, pyautogui_module=self.fake)

    def test_victory_is_left_click_once_due_to_cooldown(self):
        self.ctrl.execute("victory", build_template("victory"))
        self.ctrl.execute("victory", build_template("victory"))  # inside cooldown
        self.assertEqual(self.fake.calls, [("click", "left")])

    def test_open_palm_is_right_click(self):
        self.ctrl.execute("open_palm", build_template("open_palm"))
        self.assertEqual(self.fake.calls, [("click", "right")])

    def test_thumbs_gestures_press_volume_keys(self):
        self.ctrl.execute("thumbs_up", build_template("thumbs_up"))
        self.ctrl.execute("thumbs_down", build_template("thumbs_down"))
        self.assertEqual(
            self.fake.calls, [("press", "volumeup"), ("press", "volumedown")]
        )

    def test_point_moves_mouse_inside_screen(self):
        self.ctrl.execute("point", build_template("point"))
        self.assertEqual(len(self.fake.calls), 1)
        kind, x, y = self.fake.calls[0]
        self.assertEqual(kind, "moveTo")
        self.assertTrue(0 <= x < 1920 and 0 <= y < 1080)

    def test_finger_gun_is_double_click(self):
        self.ctrl.execute("finger_gun", build_template("finger_gun"))
        self.assertEqual(self.fake.calls, [("doubleClick",)])

    def test_scroll_down(self):
        self.ctrl.execute("iloveyou", build_template("iloveyou"))
        self.assertEqual(self.fake.calls, [("scroll", -5)])

    def test_fist_drags_and_point_keeps_drag_alive(self):
        self.ctrl.execute("fist", build_template("fist"))       # grab
        self.ctrl.execute("fist", build_template("fist"))       # still holding
        self.ctrl.execute("point", build_template("point"))     # move: drag stays down
        kinds = [c[0] for c in self.fake.calls]
        self.assertEqual(kinds, ["mouseDown", "moveTo"])
        self.assertTrue(self.ctrl.dragging)
        self.ctrl.execute("victory", build_template("victory"))  # other action releases, then clicks
        self.assertEqual(self.fake.calls[-2:], [("mouseUp",), ("click", "left")])
        self.assertFalse(self.ctrl.dragging)

    def test_release_drag_on_no_hand(self):
        self.ctrl.execute("fist", build_template("fist"))
        self.ctrl.release_drag()
        self.ctrl.release_drag()  # idempotent
        self.assertEqual(self.fake.calls, [("mouseDown",), ("mouseUp",)])

    def test_media_mode_remaps_gestures(self):
        ctrl = GestureController(dry_run=False, mode="media", pyautogui_module=self.fake)
        ctrl.execute("open_palm", build_template("open_palm"))     # play/pause
        ctrl.execute("victory", build_template("victory"))         # next track
        ctrl.execute("finger_gun", build_template("finger_gun"))   # prev track
        ctrl.execute("fist", build_template("fist"))               # mute (not drag)
        self.assertEqual(self.fake.calls, [
            ("press", "playpause"), ("press", "nexttrack"),
            ("press", "prevtrack"), ("press", "volumemute"),
        ])

    def test_presentation_mode_remaps_gestures(self):
        ctrl = GestureController(dry_run=False, mode="presentation", pyautogui_module=self.fake)
        ctrl.execute("victory", build_template("victory"))       # next slide
        ctrl.execute("open_palm", build_template("open_palm"))   # previous slide
        self.assertEqual(self.fake.calls, [("press", "pagedown"), ("press", "pageup")])

    def test_unknown_gesture_does_nothing(self):
        result = self.ctrl.execute("wave", build_template("open_palm"))
        self.assertEqual(result, "No action")
        self.assertEqual(self.fake.calls, [])


if __name__ == "__main__":
    unittest.main()
