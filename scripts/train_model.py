"""Train the gesture classifier (RandomForest) and save it to models/.

Usage:
    python scripts/train_model.py [--data data/dataset.csv] [--trees 300]

If the dataset does not exist yet, a synthetic one is generated first so
the pipeline always runs end-to-end. For a model that recognises *your*
hand, collect real samples first (``scripts/collect_data.py``) so this
script trains on ``data/dataset.csv`` that you recorded.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.features import FEATURE_DIM, feature_names  # noqa: E402
from src.gestures import LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "dataset.csv"
DEFAULT_OUTPUT = ROOT / "models" / "gesture_model.pkl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trees", type=int, default=300, help="number of trees in the forest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data.exists():
        print(f"Dataset not found ({args.data}); generating synthetic bootstrap data ...")
        from src.synthetic import generate_dataset

        X_all, y_all = generate_dataset(samples_per_class=250, seed=args.seed)
        df = pd.DataFrame(X_all, columns=feature_names())
        df["label"] = y_all
        args.data.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.data, index=False)
        print(f"  -> wrote {args.data}")

    df = pd.read_csv(args.data)
    cols = feature_names()
    missing = [c for c in cols + ["label"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset is missing columns: {missing}\nExpected header: {cols + ['label']}")

    X, y = df[cols].to_numpy(dtype=np.float32), df["label"].astype(str).to_numpy()
    classes = sorted(set(y))
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, classes={classes}")
    if len(classes) < 2 or min(np.bincount(pd.factorize(y)[0])) < 2:
        raise SystemExit("Need at least 2 samples of every gesture before training.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=args.trees, n_jobs=-1, random_state=args.seed,
        max_features="sqrt", min_samples_leaf=1,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"\nHeld-out accuracy: {acc:.2%}\n")
    print(classification_report(y_test, pred, digits=3, zero_division=0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "labels": LABELS,            # id -> gesture name
            "classes": list(model.classes_),
            "feature_dim": FEATURE_DIM,  # 63
            "heldout_accuracy": float(acc),
        },
        args.output,
    )
    print(f"Saved trained model -> {args.output}")


if __name__ == "__main__":
    main()
