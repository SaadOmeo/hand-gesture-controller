"""Collect REAL hand-gesture samples from your webcam -> data/dataset.csv

Two modes:

1) Interactive (default): a window shows your hand. Press a number key
   (0-8, shown on screen) to select the gesture, then SPACE to capture.
   Vary your hand position / angle / distance between captures.
   Press Q to quit.

        python scripts/collect_data.py

2) Automatic: capture N samples for one gesture, one every --delay sec.
   Show the gesture, keep it roughly still, let it count down.

        python scripts/collect_data.py --label point --count 150
        python scripts/collect_data.py --label victory --count 150
        ... repeat for every gesture, then: python scripts/train_model.py

Aim for ~100-200 samples per gesture, from slightly different angles.
That real data is what makes the model recognise YOUR hand reliably.
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from src.features import feature_names, normalize_landmarks  # noqa: E402
from src.gestures import LABELS  # noqa: E402
from src.hand_detector import HandDetector  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "data" / "dataset.csv"


def append_sample(path: Path, features, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(feature_names() + ["label"])
        writer.writerow([f"{v:.6f}" for v in features] + [label])


def draw_overlay(frame, lines):
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if black)")
    parser.add_argument("--label", choices=sorted(LABELS.values()), help="auto-capture this gesture")
    parser.add_argument("--count", type=int, default=150, help="(auto mode) samples to capture")
    parser.add_argument("--delay", type=float, default=0.4, help="(auto mode) seconds between captures")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Close other apps using it, or try --camera 1.")

    counts: Counter = Counter()
    selected = args.label or "open_palm"
    captured = 0
    started = time.time()

    print("Collecting ->", args.output)
    if args.label:
        print(f"Auto mode: {args.count} x '{args.label}'. Show the gesture to the camera ...")
    else:
        print(f"Keys 0-{len(LABELS) - 1} select gesture, SPACE captures, Q quits. (start: {selected})")

    with HandDetector() as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed; stopping.")
                break
            frame = cv2.flip(frame, 1)  # mirror, like looking in a mirror
            landmarks = detector.find_hands(frame)

            if landmarks:
                h, w = frame.shape[:2]
                for (x, y, _z) in landmarks:
                    cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)

            header = [
                (f"Collecting: {selected}", (0, 255, 255)),
                ("Hand: " + ("detected" if landmarks else "NOT detected - show your hand"),
                 (0, 255, 0) if landmarks else (0, 0, 255)),
            ]
            if args.label:
                header.append((f"{captured}/{args.count}  (Q to stop)", (255, 255, 255)))
            else:
                keys = "  ".join(f"{i}:{name}" for i, name in LABELS.items())
                header += [(keys, (255, 255, 255)),
                           ("SPACE = capture one sample   Q = quit", (255, 255, 255))]
            header.append((str(dict(counts)), (200, 200, 200)))
            cv2.imshow("Collect data - hand-gesture-controller", draw_overlay(frame, header))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

            if args.label:  # ---- automatic mode -------------------------
                if landmarks and time.time() - started > args.delay:
                    started = time.time()
                    append_sample(args.output, normalize_landmarks(landmarks), selected)
                    counts[selected] += 1
                    captured += 1
                    print(f"  [{captured}/{args.count}] saved '{selected}'")
                    if captured >= args.count:
                        break
            else:  # ---- interactive mode --------------------------------
                if ord("0") <= key < ord("0") + len(LABELS):
                    selected = LABELS[key - ord("0")]
                    print(f"Selected gesture: {selected}")
                elif key == ord(" "):
                    if landmarks:
                        append_sample(args.output, normalize_landmarks(landmarks), selected)
                        counts[selected] += 1
                        print(f"Saved '{selected}' (total this session: {counts[selected]})")
                    else:
                        print("No hand detected - not saved.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Samples this session: {dict(counts)}")
    print(f"Next: python scripts/train_model.py")


if __name__ == "__main__":
    main()
