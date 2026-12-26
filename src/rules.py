"""Rule-based gesture recognition from finger states (no training needed).

Why this exists: the RandomForest is trained on synthetic templates, so
on a *real* hand its confidence can drop below threshold and nothing
fires -- even though MediaPipe found the hand perfectly. This module
maps the extended-finger pattern directly to a gesture, giving an
instant, calibration-free fallback that works on real hands:

    which fingers are up?        gesture
    -----------------------      -------------------------
    index+middle+ring+pinky      open_palm   (thumb may be either way)
    index+middle+ring            three_fingers
    index+pinky+thumb            iloveyou
    index+middle                 victory     (thumb may be either way)
    index+thumb                  finger_gun
    index only                   point
    thumb only, pointing up      thumbs_up
    thumb only, pointing down    thumbs_down
    nothing                      fist

Anything else returns ``None`` (unknown pose).
"""

from __future__ import annotations

from typing import Optional, Sequence

from .features import finger_states, thumb_direction


def rule_based_gesture(landmarks: Sequence[Sequence[float]]) -> Optional[str]:
    """Map 21 landmarks to a gesture name by finger pattern, or ``None``."""
    up = {name for name, extended in finger_states(landmarks).items() if extended}
    has_thumb = "thumb" in up
    fingers = up - {"thumb"}

    # checks run most-specific first; the thumb is allowed to be either
    # way for palm / three / victory because people fold it differently
    if fingers == {"index", "middle", "ring", "pinky"}:
        return "open_palm"
    if fingers == {"index", "middle", "ring"}:
        return "three_fingers"
    if fingers == {"index", "pinky"} and has_thumb:
        return "iloveyou"
    if fingers == {"index", "middle"}:
        return "victory"
    if fingers == {"index"} and has_thumb:
        return "finger_gun"
    if fingers == {"index"}:
        return "point"
    if not fingers and has_thumb:
        direction = thumb_direction(landmarks)
        if direction == "up":
            return "thumbs_up"
        if direction == "down":
            return "thumbs_down"
        return None  # thumb sideways alone is not one of our gestures
    if not up:
        return "fist"
    return None
