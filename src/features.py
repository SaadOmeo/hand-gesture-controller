"""Feature engineering for hand landmarks.

MediaPipe returns 21 hand landmarks, each with (x, y, z):

    0  wrist
    1-4   thumb  (cmc, mcp, ip, tip)
    5-8   index  (mcp, pip, dip, tip)
    9-12  middle (mcp, pip, dip, tip)
    13-16 ring   (mcp, pip, dip, tip)
    17-20 pinky  (mcp, pip, dip, tip)

Raw coordinates depend on where the hand is in the frame and how
far it is from the camera, which would force the classifier to learn
the same gesture many times. So we normalise:

1. Translate  -- subtract the wrist landmark (landmark 0).
2. Scale      -- divide by the wrist -> middle-mcp distance (landmark 9),
                 which is roughly the size of the hand.

After this, the same pose gives (almost) the same 63 numbers wherever
the hand is in the image. 21 landmarks x 3 coordinates = 63 features.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

LANDMARK_COUNT = 21
FEATURE_DIM = LANDMARK_COUNT * 3  # 63

WRIST = 0
MIDDLE_MCP = 9
INDEX_TIP = 8
THUMB_TIP = 4
THUMB_IP = 3
PINKY_MCP = 17

# finger name -> (mcp, pip, dip, tip) landmark indices
FINGER_JOINTS: Dict[str, Tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def _as_array(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.shape != (LANDMARK_COUNT, 3):
        raise ValueError(
            f"Expected {LANDMARK_COUNT} landmarks with (x, y, z), got shape {arr.shape}"
        )
    return arr


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Return the flattened, translation- and scale-invariant feature vector.

    Args:
        landmarks: 21 ``(x, y, z)`` tuples, e.g. from MediaPipe.

    Returns:
        ``np.ndarray`` of shape ``(63,)``, dtype float32.
    """
    pts = _as_array(landmarks)
    pts = pts - pts[WRIST]  # translate: wrist becomes the origin
    scale = np.linalg.norm(pts[MIDDLE_MCP])
    if scale < 1e-9:  # degenerate hand (all points identical)
        return np.zeros(FEATURE_DIM, dtype=np.float32)
    pts = pts / scale  # scale: hand size becomes ~1.0
    return pts.reshape(-1).astype(np.float32)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def finger_states(landmarks: Sequence[Sequence[float]]) -> Dict[str, bool]:
    """Rule-based 'is this finger extended?' estimate.

    For the four fingers: extended when the tip is above the pip joint
    in image coordinates (smaller y = higher on screen). For the thumb,
    which moves sideways, extended when the tip is farther from the
    pinky mcp than the thumb ip joint is.

    This is a handy sanity check / teaching aid. The ML classifier does
    not depend on it -- it learns directly from the 63 numbers above.
    """
    states: Dict[str, bool] = {}
    for name, (_mcp, pip, _dip, tip) in FINGER_JOINTS.items():
        states[name] = landmarks[tip][1] < landmarks[pip][1]
    states["thumb"] = _dist(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) > _dist(
        landmarks[THUMB_IP], landmarks[PINKY_MCP]
    )
    return states


def fingers_up(landmarks: Sequence[Sequence[float]]) -> List[str]:
    """Names of the extended fingers, e.g. ``['index', 'middle']`` for ✌️."""
    return [name for name, up in finger_states(landmarks).items() if up]


def thumb_direction(landmarks: Sequence[Sequence[float]]) -> str:
    """Direction the thumb tip points, from the thumb ip -> tip vector.

    Returns ``"up"``, ``"down"``, or ``"sideways"``. This is what
    separates 👍 (up) from 👎 (down) and 🔫 finger-gun (sideways).
    """
    dx = landmarks[THUMB_TIP][0] - landmarks[THUMB_IP][0]
    dy = landmarks[THUMB_TIP][1] - landmarks[THUMB_IP][1]
    if abs(dy) >= abs(dx):
        return "up" if dy < 0 else "down"
    return "sideways"


def feature_names() -> List[str]:
    """Column names for the dataset CSV: x0, y0, z0, x1, y1, z1, ..."""
    return [f"{axis}{i}" for i in range(LANDMARK_COUNT) for axis in ("x", "y", "z")]
