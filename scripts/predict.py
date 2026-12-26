"""Real-time gesture control: webcam -> ML model -> OS command.

    python scripts/predict.py                # control your laptop
    python scripts/predict.py --dry-run      # show predictions only (SAFE, do this first)
    python scripts/predict.py --camera 1     # if camera 0 is black / wrong

Show a gesture to the webcam and keep it steady for a few frames:
    point          -> move mouse          victory      -> left click
    finger_gun     -> double click        open_palm    -> right click
    fist           -> drag & drop (grab, then move with `point` to drag,
                      change gesture to release)
    thumbs_up/down -> volume up/down
    three_fingers  -> scroll up           iloveyou     -> scroll down

Modes (--mode): mouse (default), media (play/pause, next/prev track,
mute), presentation (next/prev slide).

Engine (--engine): auto (default) uses the ML model at/above
--threshold confidence and automatically falls back to rule-based
finger-pattern recognition (src/rules.py) on real hands where the
synthetic-trained model's confidence is low; ml / rules force one.

Press Q in the video window to quit. pyautogui FAILSAFE is on: moving
your real mouse to a screen corner also aborts instantly.
"""

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from src.controller import GestureController  # noqa: E402
from src.features import fingers_up, normalize_landmarks  # noqa: E402
from src.hand_detector import HAND_CONNECTIONS, HandDetector  # noqa: E402
from src.rules import rule_based_gesture  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "gesture_model.pkl"


def draw_hand(frame, landmarks, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 4, color, -1)
    return frame


def load_model(path: Path):
    if not path.exists():
        raise SystemExit(
            f"Trained model not found: {path}\n"
            "Train one first:\n"
            "  python scripts/generate_synthetic_data.py\n"
            "  python scripts/train_model.py"
        )
    bundle = joblib.load(path)
    # Support both our dict bundle and a bare estimator.
    return bundle["model"] if isinstance(bundle, dict) else bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true",
                        help="print actions instead of performing them (recommended first)")
    parser.add_argument("--threshold", type=float, default=0.70,
                        help="minimum classifier confidence (default 0.70)")
    parser.add_argument("--no-action", action="store_true", help="display only, never act")
    parser.add_argument("--mode", choices=["mouse", "media", "presentation"], default="mouse",
                        help="gesture mapping profile (default: mouse)")
    parser.add_argument("--engine", choices=["auto", "ml", "rules"], default="auto",
                        help="auto = ML model with rule-based fallback (default)")
    args = parser.parse_args()

    # rules-only mode does not need a trained model at all
    model = None if args.engine == "rules" else load_model(args.model)
    controller = GestureController(dry_run=args.dry_run or args.no_action, mode=args.mode)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Close other apps using it, or try --camera 1.")

    window = f"Hand Gesture Controller [{args.mode}]  (Q to quit)"
    votes: deque = deque(maxlen=5)  # temporal smoothing: need 3/5 agreeing frames
    fps_t, frames = time.time(), 0

    print(f"Running [engine={args.engine}, mode={args.mode}]. Show a gesture to the camera. Press Q in the video window to quit.")
    if args.dry_run:
        print("[dry-run] No mouse/keyboard actions will be performed.")
    elif args.no_action:
        print("[display-only] No actions will be performed.")

    try:
        with HandDetector() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame read failed; stopping.")
                    break
                frame = cv2.flip(frame, 1)
                landmarks = detector.find_hands(frame)

                label_text, action_text = "-", "-"
                finger_text = ""
                if landmarks:
                    draw_hand(frame, landmarks)
                    finger_text = "Fingers up: " + (", ".join(fingers_up(landmarks)) or "(none)")

                    # --- ML prediction (unless rules-only engine) -------
                    raw_label, confidence = None, 0.0
                    if model is not None:
                        features = normalize_landmarks(landmarks).reshape(1, -1)
                        proba = model.predict_proba(features)[0]
                        best = int(np.argmax(proba))
                        confidence = float(proba[best])
                        raw_label = str(model.classes_[best])

                    # --- choose ML / rule-based per engine --------------
                    rule_label = rule_based_gesture(landmarks)
                    chosen, source = None, ""
                    if args.engine == "rules":
                        chosen, source = rule_label, "rule"
                    elif args.engine == "ml":
                        if confidence >= args.threshold:
                            chosen, source = raw_label, f"ML {confidence:.0%}"
                    else:  # auto: ML when confident, else rules fallback
                        if confidence >= args.threshold:
                            chosen, source = raw_label, f"ML {confidence:.0%}"
                        elif rule_label:
                            chosen, source = rule_label, "rule"

                    votes.append(chosen)
                    stable = [v for v in votes if v is not None]
                    voted, votes_n = (Counter(stable).most_common(1)[0]
                                      if stable else (None, 0))

                    if raw_label:
                        label_text = f"{raw_label} ({confidence:.0%} ML)"
                        if rule_label and rule_label != raw_label:
                            label_text += f" | rule: {rule_label}"
                    else:
                        label_text = f"rule: {rule_label or '?'}"
                    if voted and votes_n >= 3:
                        action_text = controller.execute(voted, landmarks)
                        label_text += f"  ->  {voted} [{source}]"
                    else:
                        action_text = "hold gesture steady..."
                else:
                    votes.clear()
                    controller.release_drag()  # never leave the button held down
                    label_text = "NO HAND DETECTED"
                    action_text = "show your open palm to the camera, in good light"

                frames += 1
                if time.time() - fps_t >= 1.0:
                    fps = frames / (time.time() - fps_t)
                    fps_t, frames = time.time(), 0
                else:
                    fps = 0.0

                cv2.putText(frame, f"Gesture: {label_text}", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Action : {action_text}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255) if label_text == "NO HAND DETECTED" else (0, 255, 0),
                            2, cv2.LINE_AA)
                if finger_text:
                    cv2.putText(frame, finger_text, (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"{fps:.0f} FPS   Q = quit   {'DRY-RUN' if args.dry_run else ''}",
                            (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        controller.release_drag()
        cap.release()
        cv2.destroyAllWindows()
        print("Bye.")


if __name__ == "__main__":
    main()
