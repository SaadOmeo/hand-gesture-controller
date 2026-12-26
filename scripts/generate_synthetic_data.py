"""Generate a bootstrap dataset from hand-written pose templates.

This lets you train a working model instantly, with no camera involved.
Later, replace / extend it with real webcam captures from
``scripts/collect_data.py`` for best accuracy on your own hand.

Usage:
    python scripts/generate_synthetic_data.py [--per-class 250] [--seed 42]
    python scripts/generate_synthetic_data.py --output data/dataset.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.features import feature_names  # noqa: E402
from src.synthetic import generate_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "data" / "dataset.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=250, help="samples per gesture")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    X, labels = generate_dataset(samples_per_class=args.per_class, seed=args.seed)
    df = pd.DataFrame(X, columns=feature_names())
    df["label"] = labels

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} samples ({args.per_class} x {df['label'].nunique()} gestures) -> {args.output}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
