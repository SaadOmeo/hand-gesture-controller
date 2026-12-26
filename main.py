"""Entry point: `python main.py [--dry-run] [--camera 1]`

Equivalent to `python scripts/predict.py ...` -- kept at the repo root
so the first command a visitor tries is the obvious one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from scripts.predict import main  # noqa: E402

if __name__ == "__main__":
    main()
