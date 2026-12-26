# 🤝 Contributing

Thanks for your interest! Issues and pull requests are welcome.

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/hand-gesture-controller.git
cd hand-gesture-controller
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
python scripts/generate_synthetic_data.py
python scripts/train_model.py
```

## ✅ Before opening a PR

```bash
python -m unittest discover -s tests -v     # all tests must pass
python main.py --dry-run                    # sanity-check with your webcam
```

## 🎮 Adding a new gesture

1. Add the label to `LABELS` and its action to `ACTION_MAP` in `src/gestures.py`.
2. Add a pose template in `src/synthetic.py` (`build_template`) so the bootstrap dataset includes it.
3. Record real samples: `python scripts/collect_data.py --label <gesture> --count 150`
4. Retrain: `python scripts/train_model.py` — and add a test in `tests/`.

## 📝 Guidelines

- Keep the code simple and readable; match the style of the surrounding files.
- No webcam/display/MediaPipe assumptions in unit tests (tests must run in CI headless).
- Update the README gesture table if you add or change a gesture.
- One feature per PR, please — and a clear description of what you changed and how you tested it.
