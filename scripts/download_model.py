"""Download the MediaPipe HandLandmarker model file (~8 MB, one time).

Usage:
    python scripts/download_model.py [--force]

The file is saved to ``models/hand_landmarker.task`` and is git-ignored;
this script re-fetches it after every ``git clone``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hand_detector import DEFAULT_MODEL_PATH, download_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    path = download_model(args.output, force=args.force)
    print(f"HandLandmarker model ready: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
