<p align="center">
  <img src="assets/banner.svg" alt="Hand Gesture Controller — control your laptop with your hand" width="100%" />
</p>

<h1 align="center">🤚 Hand Gesture Controller</h1>

<p align="center">
  <strong>Control your laptop without touching the mouse or keyboard.</strong><br/>
  Show a hand gesture to your webcam → an ML model recognises it in real time →<br/>
  your computer moves the cursor, clicks, scrolls, and changes the volume.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.14-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10–3.14" />
  <img src="https://img.shields.io/badge/MediaPipe-Tasks%20API-00C853?style=for-the-badge&logo=mediapipe&logoColor=white" alt="MediaPipe" />
  <img src="https://img.shields.io/badge/OpenCV-Webcam-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/ML-RandomForest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn RandomForest" />
  <img src="https://img.shields.io/badge/Tests-26%20passing-brightgreen?style=for-the-badge&logo=githubactions&logoColor=white" alt="26 tests passing" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License" />
</p>

<p align="center">
  <a href="#-quick-start">🚀 Quick Start</a> ·
  <a href="#-gestures--commands">🎮 Gestures</a> ·
  <a href="#-how-the-ml-works">🧠 How It Works</a> ·
  <a href="#-project-structure">📁 Project Structure</a> ·
  <a href="#-troubleshooting">🛠 Troubleshooting</a> ·
  <a href="CONTRIBUTING.md">🤝 Contributing</a>
</p>

---

<!-- 🎬 DEMO: record a short screen-.gif of yourself controlling the mouse
     with gestures, save it as assets/demo.gif, then uncomment the block below.
<p align="center">
  <img src="assets/demo.gif" alt="Demo: controlling the laptop with hand gestures" width="85%" />
</p>
-->

## ✨ Features

| | |
|---|---|
| 🎥 **Real-time webcam tracking** | MediaPipe HandLandmarker with 21 landmarks per hand, per frame |
| 🧠 **Real ML model** | RandomForest classifier on 63 normalised landmark features — no GPU needed |
| 🖱️ **Full desktop control** | Move, click, double-click, drag & drop, scroll both ways, volume — plus media & presentation modes |
| 🛡️ **Safe by default** | `--dry-run` mode, confidence threshold, temporal voting, click cooldowns, mouse-corner failsafe |
| 🎓 **Train on YOUR hand** | Built-in webcam data collector — ~150 samples per gesture is enough |
| ⚡ **Works instantly** | Ships with synthetic bootstrap data so the pipeline runs before you record anything |
| 🧪 **Tested** | 26 unit tests + GitHub Actions CI |

## 🎮 Gestures & Commands

| Gesture | Emoji | Command |
|---|---|---|
| Index finger only | ☝️ `point` | Move mouse cursor — follows your fingertip |
| Index + middle | ✌️ `victory` | Left click |
| Index up + thumb out (finger gun) | 🔫 `finger_gun` | Double click — open files/apps |
| Open palm (5 fingers) | ✋ `open_palm` | Right click |
| Closed fist | ✊ `fist` | **Drag & drop:** grabs the mouse button; move with ☝️ `point` to drag, change gesture to release |
| Thumb up | 👍 `thumbs_up` | Volume up (repeats while held) |
| Thumb down | 👎 `thumbs_down` | Volume down (repeats while held) |
| Index + middle + ring | 🤟 `three_fingers` | Scroll up (repeats while held) |
| Thumb + index + pinky (iloveyou) | 🤟 `iloveyou` | Scroll down (repeats while held) |

> Hold a gesture steady for a few frames and the command fires. Clicks are
> rate-limited; scroll/volume repeat at a comfortable rate while held.

### 🎛️ Modes: mouse · media · presentation

The same 9 gestures, three jobs — pick with `--mode`:

```bash
python main.py                    # 🖱️ mouse (default): table above
python main.py --mode media       # 🎵 open_palm = play/pause · victory = next track · finger_gun = previous track · fist = mute
python main.py --mode presentation  # 🎤 victory = next slide · open_palm = previous slide · finger_gun = Esc (exit slideshow)
```

## 🧠 How the ML Works

```mermaid
flowchart LR
    A["🎥 Laptop Webcam"] --> B["👁️ MediaPipe<br/>21 hand landmarks"]
    B --> C["✂️ Feature Engineering<br/>63 normalised features"]
    C --> D["🧠 RandomForest<br/>Classifier"]
    D --> E{"Confidence<br/>≥ 70%?"} -- no --> A
    E -- yes, 3 of 5 frames --> F["🖱️ OS Command<br/>click · scroll · volume"]
    F --> A
```

1. **Hand tracking — MediaPipe** finds 21 landmarks (wrist + every finger joint) per frame. This project uses the current **Tasks API** because the legacy `mp.solutions.hands` API was removed in newer MediaPipe/Python versions (it still falls back to legacy when available).
2. **Feature engineering** (`src/features.py`): subtract the wrist landmark (translation invariance) and divide by wrist→middle-knuckle distance (scale invariance) → **63 features** (21 × xyz). The same ✌️ looks the same anywhere in frame, near or far.
3. **Classifier — RandomForest** (scikit-learn, 300 trees): fast, CPU-only, accurate on 63 features, with confidence scores. Only predictions ≥ 70% count.
4. **Temporal smoothing:** a gesture must win 3 of the last 5 frames before it acts — kills one-frame flicker.
5. **Controller** turns the winning gesture into a `pyautogui` action with cooldowns + cursor smoothing.

**Why not train a CNN from scratch?** MediaPipe already solved the hard perception problem (finding the hand) on millions of images. We train only the small gesture-specific head — which is why 100–200 webcam samples per gesture is enough.

<details>
<summary><b>Add your own gesture (3 steps)</b></summary>

1. Add its name to `LABELS` in [`src/gestures.py`](src/gestures.py) and map it in `ACTION_MAP`.
2. Record samples: `python scripts/collect_data.py --label <your_gesture> --count 150`
3. Retrain and run: `python scripts/train_model.py` → `python main.py`

</details>

## 🚀 Quick Start

**Requirements:** Python **3.10–3.14**, a webcam, ~200 MB disk space.
*Windows / macOS / Linux — volume keys need a normal desktop session (Wayland may block synthetic input on Linux).*

### Windows (PowerShell)

```powershell
git clone https://github.com/<your-username>/hand-gesture-controller.git
cd hand-gesture-controller

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
python scripts/download_model.py            # MediaPipe model, one time (~8 MB)
python scripts/generate_synthetic_data.py    # bootstrap dataset (no camera needed)
python scripts/train_model.py                # train your first model

python main.py --dry-run   # ✅ SAFE first run: predictions only, nothing is clicked
python main.py             # 🎮 real control
```

> The default **auto engine** uses the ML model when confident and falls back to
> rule-based finger-pattern recognition (`src/rules.py`) — so gestures work on a
> real hand even before you record your own training data. Force one with
> `--engine ml` or `--engine rules`. If gestures don't trigger, run
> `python scripts/diagnose.py` and read its output (see Troubleshooting).

### Linux / macOS

```bash
git clone https://github.com/<your-username>/hand-gesture-controller.git
cd hand-gesture-controller

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
python scripts/generate_synthetic_data.py
python scripts/train_model.py

python main.py --dry-run
python main.py
```

> **Safety:** `--dry-run` never touches your mouse/keyboard. In real mode, `pyautogui.FAILSAFE` is on — **slam your real mouse into any screen corner to abort instantly**, or press `Q` in the camera window.

## 🎥 Make It Recognise YOUR Hand

The synthetic model proves the pipeline works, but real accuracy comes from your own hand, lighting, and camera. Record ~100–200 samples per gesture, varying angle/distance slightly:

```bash
# Interactive: keys 0–6 pick the gesture, SPACE captures, Q quits
python scripts/collect_data.py

# …or one gesture at a time:
python scripts/collect_data.py --label point          --count 150
python scripts/collect_data.py --label victory        --count 150
python scripts/collect_data.py --label open_palm      --count 150
python scripts/collect_data.py --label fist           --count 150
python scripts/collect_data.py --label thumbs_up      --count 150
python scripts/collect_data.py --label thumbs_down    --count 150
python scripts/collect_data.py --label three_fingers  --count 150
python scripts/collect_data.py --label iloveyou       --count 150
python scripts/collect_data.py --label finger_gun     --count 150

python scripts/train_model.py
python main.py --dry-run    # check the labels look right
python main.py              # then go live 🚀
```

## 📁 Project Structure

```
hand-gesture-controller/
├── main.py                        # ⭐ entry point: python main.py [--dry-run]
├── requirements.txt
├── README.md · LICENSE (MIT) · CONTRIBUTING.md
├── assets/
│   ├── banner.svg                 # README banner
│   └── social-preview.svg         # GitHub social preview image
├── src/
│   ├── gestures.py                # gesture labels + gesture → action mapping
│   ├── features.py                # 21 landmarks → 63 normalised ML features
│   ├── hand_detector.py           # MediaPipe wrapper (Tasks API + legacy fallback)
│   ├── synthetic.py               # pose templates + augmentation (bootstrap data)
│   └── controller.py              # gesture → mouse / keyboard / volume actions
├── scripts/
│   ├── download_model.py          # fetch MediaPipe .task model (~8 MB, one time)
│   ├── generate_synthetic_data.py # instant bootstrap dataset (no camera needed)
│   ├── collect_data.py            # record REAL samples from YOUR webcam
│   ├── train_model.py             # train RandomForest → models/gesture_model.pkl
│   └── predict.py                 # real-time recognition + control loop
├── data/                          # dataset.csv (generated, git-ignored)
├── models/                        # gesture_model.pkl + hand_landmarker.task (generated)
└── tests/                         # 26 unittest tests (no camera/display needed)
```

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| 👁️ Hand tracking | MediaPipe HandLandmarker (Tasks API) |
| 🎥 Camera / drawing | OpenCV |
| 🧠 Classifier | scikit-learn RandomForest (300 trees) |
| 🔢 Features | NumPy — 63 translation/scale-invariant landmark features |
| 🖱️ OS control | PyAutoGUI |
| 🐍 Language | Python 3.10–3.14 |

## 🧪 Tests

```bash
python -m unittest discover -s tests -v
```

Feature-invariance, finger-state, controller (with a fake `pyautogui`), and detector smoke tests. GitHub Actions runs the same suite plus the training pipeline on every push.

## 🛠 Troubleshooting

<details>
<summary><b>Black / wrong camera</b></summary>

Close apps using the camera (Zoom/Teams/browser), then try `python main.py --camera 1`.
</details>

<details>
<summary><b><code>model not found</code> / MediaPipe <code>solutions</code> error</b></summary>

Run `python scripts/download_model.py` and `pip install -r requirements.txt`. This project targets the current MediaPipe Tasks API, so old tutorial code using `mp.solutions.hands` will not work on Python 3.13+.
</details>

<details>
<summary><b><code>gesture_model.pkl not found</code></b></summary>

Run `python scripts/train_model.py` to train one.
</details>

<details>
<summary><b>Camera window opens but gestures don't trigger</b></summary>

Run the diagnostic — it prints exactly what the pipeline sees, twice a second:

```bash
python scripts/diagnose.py     # show gestures slowly while it runs
```

- `hand=NO` always → camera/light/framing: sit in bright light, palm facing the camera at ~30–60 cm, whole hand in frame, and try `--camera 1` if the image is black. The app window now also shows **NO HAND DETECTED** in red in this case.
- `hand=YES` but `ML=…` shows a low % → normal for the synthetic-trained model on a real hand. The default `--engine auto` falls back to the rule-based recogniser in this case; you can also force it with `--engine rules`.
- `rule=None` → that pose isn't one of the 9 gestures, or a finger is being misread — the `fingers=[…]` list in the output shows which fingers the app thinks are up.
- For best long-term accuracy, record your own samples with `scripts/collect_data.py` and retrain.
</details>

<details>
<summary><b>Gesture never triggers, or the wrong one fires</b></summary>

Hold it steady, well-lit, and fully in frame. Lower the bar with `--threshold 0.55`, and — most importantly — record your own samples with `scripts/collect_data.py` and retrain (see *Make It Recognise YOUR Hand* above).
</details>

<details>
<summary><b>Mouse jumps around / PyAutoGUI fails</b></summary>

Keep the hand steady (the cursor follows the index fingertip only for `point`). On Linux use an X11 session (not Wayland); on macOS grant Accessibility permission to your terminal/IDE.
</details>

## 🤝 Contributing

Issues and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for how to get started, run the tests, and add a new gesture.

## 📄 License

MIT — see [LICENSE](LICENSE). MediaPipe model files remain under Google's MediaPipe terms; they are downloaded, not redistributed, by this repo.

---

<p align="center">
  Made with ❤️, a webcam, and machine learning<br/>
  ⭐ Star this repo if you found it useful!
</p>
