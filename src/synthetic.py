"""Synthetic hand-pose templates + augmentation.

Why this exists: the repo should work (and produce a trainable model)
*before* you ever point a webcam at it. We therefore ship simple,
hand-written 21-landmark templates for every gesture and generate
variations of them (rotation, scale, shift, mirroring, noise).

The trained model from purely synthetic data is a bootstrap: good
enough to verify the whole pipeline end-to-end. For real-world accuracy
on *your* hand / *your* lighting, collect real data with
``scripts/collect_data.py`` and retrain -- see the README.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .features import FEATURE_DIM, normalize_landmarks
from .gestures import LABELS

Point = Tuple[float, float]

# --- Open-palm skeleton: wrist at (0.50, 0.85), fingers pointing up -------
_PALM: List[Point] = [
    (0.50, 0.85),                                            # 0 wrist
    (0.42, 0.72), (0.36, 0.62), (0.31, 0.53), (0.28, 0.44),  # 1-4 thumb (extended)
    (0.43, 0.60), (0.42, 0.46), (0.41, 0.37), (0.41, 0.28),  # 5-8 index
    (0.50, 0.58), (0.50, 0.42), (0.50, 0.32), (0.50, 0.22),  # 9-12 middle
    (0.57, 0.60), (0.58, 0.45), (0.59, 0.35), (0.60, 0.26),  # 13-16 ring
    (0.64, 0.65), (0.66, 0.53), (0.67, 0.45), (0.68, 0.37),  # 17-20 pinky
]

_FINGER_SLOTS: Dict[str, Tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# Folded finger: joints curl down toward the palm instead of pointing up.
_FOLDED: Dict[str, List[Point]] = {
    "index": [(0.43, 0.60), (0.435, 0.525), (0.44, 0.595), (0.45, 0.655)],
    "middle": [(0.50, 0.58), (0.50, 0.51), (0.505, 0.59), (0.51, 0.65)],
    "ring": [(0.57, 0.60), (0.57, 0.52), (0.575, 0.60), (0.58, 0.655)],
    "pinky": [(0.64, 0.65), (0.645, 0.58), (0.65, 0.63), (0.655, 0.68)],
}

_THUMB_EXTENDED: List[Point] = [(0.42, 0.72), (0.36, 0.62), (0.31, 0.53), (0.28, 0.44)]
_THUMB_CLOSED: List[Point] = [(0.41, 0.70), (0.445, 0.635), (0.50, 0.60), (0.56, 0.60)]
_THUMB_UP: List[Point] = [(0.42, 0.70), (0.38, 0.58), (0.36, 0.48), (0.35, 0.36)]
_THUMB_DOWN: List[Point] = [(0.43, 0.68), (0.41, 0.76), (0.40, 0.84), (0.39, 0.92)]
# Finger gun: thumb sticks straight out to the side (horizontal), index up.
_THUMB_SIDEWAYS: List[Point] = [(0.42, 0.72), (0.35, 0.67), (0.28, 0.645), (0.22, 0.625)]


def build_template(gesture: str) -> List[Tuple[float, float, float]]:
    """Return the 21 ``(x, y, z)`` template landmarks for a gesture name."""
    pts: List[Tuple[float, float, float]] = [(x, y, 0.0) for x, y in _PALM]

    def fold(*fingers: str) -> None:
        for finger in fingers:
            for idx, (x, y) in zip(_FINGER_SLOTS[finger], _FOLDED[finger]):
                pts[idx] = (x, y, 0.0)

    def set_thumb(joints: List[Point]) -> None:
        for idx, (x, y) in zip((1, 2, 3, 4), joints):
            pts[idx] = (x, y, 0.0)

    if gesture == "open_palm":
        pass  # template already is an open palm
    elif gesture == "fist":
        fold("index", "middle", "ring", "pinky")
        set_thumb(_THUMB_CLOSED)
    elif gesture == "point":
        fold("middle", "ring", "pinky")
        set_thumb(_THUMB_CLOSED)
    elif gesture == "victory":
        fold("ring", "pinky")
        set_thumb(_THUMB_CLOSED)
        # spread index / middle into a V
        pts[8] = (0.37, 0.27, 0.0)
        pts[12] = (0.54, 0.21, 0.0)
    elif gesture == "three_fingers":
        fold("pinky")
        set_thumb(_THUMB_CLOSED)
    elif gesture == "thumbs_up":
        fold("index", "middle", "ring", "pinky")
        set_thumb(_THUMB_UP)
    elif gesture == "thumbs_down":
        fold("index", "middle", "ring", "pinky")
        set_thumb(_THUMB_DOWN)
    elif gesture == "iloveyou":
        # thumb + index + pinky up, middle + ring folded ("I love you" sign)
        fold("middle", "ring")
        set_thumb(_THUMB_EXTENDED)
    elif gesture == "finger_gun":
        # index up, thumb out to the side, other fingers folded
        fold("middle", "ring", "pinky")
        set_thumb(_THUMB_SIDEWAYS)
    else:
        raise ValueError(f"Unknown gesture {gesture!r}. Known: {sorted(LABELS.values())}")
    return pts


def augment(landmarks: Sequence[Tuple[float, float, float]], rng: np.random.Generator):
    """Random rotation/scale/shift/mirror/noise around the wrist."""
    pts = np.asarray(landmarks, dtype=np.float64).copy()
    wrist = pts[0].copy()

    angle = math.radians(rng.uniform(-25, 25))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    scale = rng.uniform(0.85, 1.15)
    mirror = -1.0 if rng.random() < 0.4 else 1.0  # simulate the other hand

    rel = pts[:, :2] - wrist[:2]
    rotated = np.empty_like(rel)
    rotated[:, 0] = mirror * (cos_a * rel[:, 0] - sin_a * rel[:, 1]) * scale
    rotated[:, 1] = (sin_a * rel[:, 0] + cos_a * rel[:, 1]) * scale
    pts[:, :2] = wrist[:2] + rotated
    pts[:, 0] += rng.uniform(-0.08, 0.08)
    pts[:, 1] += rng.uniform(-0.08, 0.08)
    pts[:, :2] += rng.normal(0, 0.007, size=(len(pts), 2))
    pts[:, 2] = rng.normal(0, 0.01, size=len(pts))
    return [tuple(p) for p in pts]


def generate_dataset(samples_per_class: int = 250, seed: int = 42):
    """Return ``(X, y_names)``: features plus string labels, ready to train on."""
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for gesture in LABELS.values():
        template = build_template(gesture)
        for _ in range(samples_per_class):
            features.append(normalize_landmarks(augment(template, rng)))
            labels.append(gesture)
    X = np.asarray(features, dtype=np.float32)
    assert X.shape == (samples_per_class * len(LABELS), FEATURE_DIM)
    return X, labels
