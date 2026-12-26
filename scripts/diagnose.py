"""Diagnose why gestures may not be triggering. Prints to the terminal.

Runs the camera for a few seconds (no window, no mouse control) and,
twice a second, prints what the pipeline actually sees:

    hand=YES  fingers=[index, middle]  ML=victory 62%  rule=victory
    hand=NO

Then try each gesture slowly and read the lines it produces:
* always ``hand=NO``        -> camera/light/framing problem (see README)
* ``hand=YES`` but ML low % -> normal for the synthetic-trained model;
                               the rule column / `auto` engine handles it
* ``rule=None``             -> that pose isn't one of the 9 gestures, or
                               a finger is being read as up/down wrongly

Usage:
    python scripts/diagnose.py [--seconds 15] [--camera 0]

Copy-paste the output when asking for help.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from src.features import fingers_up, normalize_landmarks  # noqa: E402
from src.hand_detector import HandDetector  # noqa: E402
from src.rules import rule_based_gesture  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "gesture_model.pkl")
    args = parser.parse_args()

    model = None
    if args.model.exists():
        bundle = joblib.load(args.model)
        model = bundle["model"] if isinstance(bundle, dict) else bundle
    else:
        print(f"WARNING: model not found at {args.model} (rule column still works)")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Close other apps using it, or try --camera 1.")

    print(f"Diagnosing for {args.seconds:.0f}s — show gestures slowly now...\n")
    start, last_print, seen = time.time(), 0.0, 0
    try:
        with HandDetector() as detector:
            print(f"MediaPipe backend: {detector.backend}")
            while time.time() - start < args.seconds:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame read failed!")
                    break
                landmarks = detector.find_hands(cv2.flip(frame, 1))
                now = time.time()
                if now - last_print < 0.5:
                    continue
                last_print = now
                if not landmarks:
                    print("hand=NO")
                    continue
                seen += 1
                ml_text = "ML=n/a"
                if model is not None:
                    proba = model.predict_proba(normalize_landmarks(landmarks).reshape(1, -1))[0]
                    best = int(np.argmax(proba))
                    ml_text = f"ML={model.classes_[best]} {proba[best]:.0%}"
                print(f"hand=YES  fingers={fingers_up(landmarks)}  {ml_text}  "
                      f"rule={rule_based_gesture(landmarks)}")
    finally:
        cap.release()

    print(f"\nDone. Hand was detected in {seen} samples.")
    if seen == 0:
        print("-> The camera/MediaPipe never saw a hand: check light, framing,")
        print("   hand distance (~30-60 cm, palm facing camera), and --camera index.")
    else:
        print("-> Hand detection works. Use `python main.py --dry-run` (auto engine:")
        print("   ML model with rule-based fallback) and hold each gesture steady.")


if __name__ == "__main__":
    main()
