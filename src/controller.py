"""Translate a predicted gesture into useful OS-level laptop commands.

Mouse profile (default):
    point          -> move the mouse to the index fingertip (mirrored)
    victory        -> left click
    finger_gun     -> double click (open files / apps)
    open_palm      -> right click
    fist           -> drag & drop: hold the mouse button down while the
                      gesture is held; released automatically when you
                      change gesture, show no hand, or quit the app
    thumbs_up/down -> volume up / down (repeat while held)
    three_fingers  -> scroll up   (repeats while held)
    iloveyou       -> scroll down (repeats while held)

Extra profiles (--mode in predict.py):
    media          -> open_palm=play/pause, victory=next track,
                      finger_gun=previous track, fist=mute
    presentation   -> victory=next slide, open_palm=previous slide,
                      finger_gun=Esc (exit slideshow)

Safety / sanity features:
* ``dry_run=True`` prints the action instead of doing it -- use this
  the first time you run the app.
* Actions are rate-limited (clicks: ``cooldown``; held volume/scroll:
  shorter cooldowns), so holding a gesture doesn't spam 90 clicks.
* A drag is always released on gesture change / no-hand / shutdown.
* Mouse movement is exponentially smoothed (glides, not jitter).
* ``pyautogui.FAILSAFE`` stays enabled: slam the real mouse into a
  screen corner to abort the program instantly.
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Sequence, Tuple

from .features import INDEX_TIP
from .gestures import ACTION_DESCRIPTIONS, ACTION_MAP, ACTION_PROFILES

Landmark = Tuple[float, float, float]

# action -> pyautogui key name, for all simple key-press actions
_KEY_ACTIONS = {
    "press_esc": "esc",
    "volume_up": "volumeup",
    "volume_down": "volumedown",
    "play_pause": "playpause",
    "next_track": "nexttrack",
    "prev_track": "prevtrack",
    "mute": "volumemute",
    "next_slide": "pagedown",
    "prev_slide": "pageup",
}

# Held gestures repeat quickly; one-shot clicks wait longer.
_REPEAT_COOLDOWNS = {"scroll_up": 0.18, "scroll_down": 0.18,
                     "volume_up": 0.35, "volume_down": 0.35}


class GestureController:
    def __init__(
        self,
        dry_run: bool = False,
        cooldown: float = 0.8,
        smoothing: float = 0.5,
        mode: str = "mouse",
        pyautogui_module=None,
    ) -> None:
        """
        Args:
            dry_run: if True, only *describe* actions, never perform them.
            cooldown: minimum seconds between two identical one-shot actions.
            smoothing: mouse smoothing factor in (0, 1]; 1 = no smoothing.
            mode: "mouse" (default), "media", or "presentation".
            pyautogui_module: inject a fake in tests; ``None`` lazily
                imports the real ``pyautogui`` on first use.
        """
        if mode not in ACTION_PROFILES:
            raise ValueError(f"Unknown mode {mode!r}. Known: {sorted(ACTION_PROFILES)}")
        self.dry_run = dry_run
        self.cooldown = cooldown
        self.smoothing = smoothing
        self.mode = mode
        self._pyautogui = pyautogui_module
        self._last_fired: Dict[str, float] = {}
        self._prev_cursor: Optional[Tuple[int, int]] = None
        self._dragging = False

    # -- plumbing --------------------------------------------------------
    def _pg(self):
        if self._pyautogui is None:
            import pyautogui  # lazy: keeps imports light & testable

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.01
            self._pyautogui = pyautogui
        return self._pyautogui

    def _ready(self, action: str) -> bool:
        wait = _REPEAT_COOLDOWNS.get(action, self.cooldown)
        now = time.monotonic()
        if now - self._last_fired.get(action, -1e9) < wait:
            return False
        self._last_fired[action] = now
        return True

    def _resolve(self, gesture: str) -> Tuple[str, str, bool]:
        """(action, description, known?) for a gesture in the active profile."""
        overrides = ACTION_PROFILES.get(self.mode, {})
        if gesture in overrides:
            action = overrides[gesture]
        elif gesture in ACTION_MAP:
            action = ACTION_MAP[gesture]
        else:
            return "none", ACTION_DESCRIPTIONS["none"], False
        return action, ACTION_DESCRIPTIONS.get(action, action), True

    @property
    def dragging(self) -> bool:
        return self._dragging

    def release_drag(self) -> None:
        """Release a held mouse button (drag) if one is active. Safe to call anytime."""
        if self._dragging:
            self._dragging = False
            if not self.dry_run:
                self._pg().mouseUp()

    # -- main entry point -------------------------------------------------
    def execute(
        self,
        gesture: str,
        landmarks: Optional[Sequence[Landmark]] = None,
        mirror: bool = True,
    ) -> str:
        """Perform the action mapped to ``gesture``. Returns a description."""
        action, description, known = self._resolve(gesture)
        if not known:
            self.release_drag()
            return description

        # --- drag & drop (stateful: press once, keep holding) ----------
        if action == "drag":
            if self.dry_run:
                print(f"[dry-run] {description}  <- {gesture}")
                return description
            if not self._dragging:
                self._pg().mouseDown()
                self._dragging = True
            return description

        # moving the cursor keeps an active drag alive (drag & drop:
        # hold a fist to grab, then move with `point`); any other
        # action ends the drag first
        if action == "move_mouse":
            return self._move_mouse(landmarks, mirror, description)

        self.release_drag()

        # --- one-shot / repeating discrete actions ---------------------
        if not self._ready(action):
            return f"{description} (cooldown)"

        if self.dry_run:
            print(f"[dry-run] {description}  <- {gesture}")
            return description

        pg = self._pg()
        if action == "left_click":
            pg.click()
        elif action == "right_click":
            pg.click(button="right")
        elif action == "double_click":
            pg.doubleClick()
        elif action == "scroll_up":
            pg.scroll(5)
        elif action == "scroll_down":
            pg.scroll(-5)
        elif action in _KEY_ACTIONS:
            pg.press(_KEY_ACTIONS[action])
        return description

    # -- mouse movement -----------------------------------------------------
    def _move_mouse(self, landmarks, mirror: bool, description: str) -> str:
        if not landmarks:
            return description
        pg = self._pg() if not self.dry_run else None

        if self.dry_run:
            tip = landmarks[INDEX_TIP]
            print(f"[dry-run] {description} -> fingertip at ({tip[0]:.2f}, {tip[1]:.2f})")
            return description

        screen_w, screen_h = pg.size()
        x, y = landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1]
        if mirror:  # webcam view is a mirror image of you
            x = 1.0 - x
        target_x = int(min(max(x, 0.0), 1.0) * (screen_w - 1))
        target_y = int(min(max(y, 0.0), 1.0) * (screen_h - 1))

        if self._prev_cursor is None:
            self._prev_cursor = (target_x, target_y)
        else:
            px, py = self._prev_cursor
            a = self.smoothing
            self._prev_cursor = (
                int(px + a * (target_x - px)),
                int(py + a * (target_y - py)),
            )
        pg.moveTo(*self._prev_cursor)
        return description
