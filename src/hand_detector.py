"""Webcam hand detection with MediaPipe.

Two MediaPipe APIs exist in the wild:

* **Tasks API** (``mediapipe.tasks`` + a ``hand_landmarker.task`` model
  file) -- current, works on Python 3.10-3.14. Preferred here.
* **Legacy API** (``mediapipe.solutions.hands``) -- found in most old
  tutorials; removed in newer MediaPipe releases. Used as a fallback
  only when it is available and no Tasks model file can be obtained.

Both are funnelled into one result format: a list of 21 ``(x, y, z)``
tuples (normalised image coordinates), or ``None`` when no hand is seen.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

Landmark = Tuple[float, float, float]

# Pairs of landmark indices connected by a bone -- used only for drawing.
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),                    # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),                    # index
    (5, 9), (9, 10), (10, 11), (11, 12),               # middle
    (9, 13), (13, 14), (14, 15), (15, 16),             # ring
    (13, 17), (17, 18), (18, 19), (19, 20),            # pinky
    (0, 17),                                            # palm base
]


def download_model(dest: Path = DEFAULT_MODEL_PATH, force: bool = False) -> Path:
    """Download the HandLandmarker .task model file (once). Returns its path."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand tracking model -> {dest} (one-time, ~8 MB) ...")
    urllib.request.urlretrieve(MODEL_URL, dest)
    print("Download complete.")
    return dest


class HandDetector:
    """Detect one hand per webcam frame. Use as a context manager."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        auto_download: bool = True,
    ) -> None:
        self._backend = None          # "tasks" | "legacy"
        self._landmarker = None        # Tasks HandLandmarker
        self._hands = None             # legacy mp.solutions.hands.Hands
        self._last_timestamp_ms = 0
        self.max_num_hands = max_num_hands

        import mediapipe as mp  # local import: heavy, and not needed by tests

        self._mp = mp
        model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

        # --- Preferred: Tasks API -------------------------------------
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if not model_path.exists():
                if not auto_download:
                    raise FileNotFoundError(f"Model file not found: {model_path}")
                download_model(model_path)

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
            return
        except Exception as tasks_error:  # noqa: BLE001 - fall back to legacy
            self._tasks_error = tasks_error

        # --- Fallback: legacy solutions API (older mediapipe) ----------
        try:
            self._hands = mp.solutions.hands.Hands(
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._backend = "legacy"
            return
        except Exception as legacy_error:  # noqa: BLE001
            raise RuntimeError(
                "Could not initialise MediaPipe hand detection.\n"
                f"  Tasks API error : {getattr(self, '_tasks_error', None)!r}\n"
                f"  Legacy API error: {legacy_error!r}\n"
                "Fix: run `python scripts/download_model.py`, then "
                "`pip install -r requirements.txt`."
            ) from legacy_error

    @property
    def backend(self) -> str:
        return self._backend

    def find_hands(self, frame_bgr) -> Optional[List[Landmark]]:
        """Return 21 landmarks for the first detected hand, else ``None``.

        ``frame_bgr`` is a NumPy image exactly as returned by
        ``cv2.VideoCapture.read()``.
        """
        import numpy as np

        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])  # BGR -> RGB

        if self._backend == "tasks":
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
            now_ms = int(time.time() * 1000)
            self._last_timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
            result = self._landmarker.detect_for_video(image, self._last_timestamp_ms)
            if not result.hand_landmarks:
                return None
            return [(lm.x, lm.y, lm.z) for lm in result.hand_landmarks[0]]

        # legacy backend
        frame_rgb.flags.writeable = False
        result = self._hands.process(frame_rgb)
        frame_rgb.flags.writeable = True
        if not result.multi_hand_landmarks:
            return None
        return [(lm.x, lm.y, lm.z) for lm in result.multi_hand_landmarks[0].landmark]

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
