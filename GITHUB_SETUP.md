# 📤 GitHub Setup — copy-paste checklist

Everything you need to publish this repo nicely. (You may delete this file
before uploading, or keep it — either is fine.)

---

## 1️⃣ Create the repository on GitHub

- **Repository name:** `hand-gesture-controller`
- **Visibility:** 🌍 Public
- **Do NOT** tick "Add a README" / ".gitignore" / "license" — this folder
  already contains all of them.

## 2️⃣ Repo description & topics (About box)

After creating the repo: click the ⚙️ gear next to **About** (right sidebar)
and paste:

**Description (copy this):**
```
🤚 Control your laptop with hand gestures through your webcam — MediaPipe hand landmarks + a RandomForest ML model that moves the mouse, clicks, scrolls & controls volume in real time.
```

**Website:** leave blank (or paste your repo URL once it's live).

**Topics (copy each one, press Enter after each):**
```
machine-learning
mediapipe
opencv
hand-gesture-recognition
computer-vision
hand-tracking
gesture-control
python
scikit-learn
random-forest
webcam
pyautogui
artificial-intelligence
human-computer-interaction
```

## 3️⃣ Upload the files (choose one way)

### Option A — GitHub website (no Git needed)

1. Open your new empty repo → **uploading an existing file**
2. Drag in the whole `hand-gesture-controller` folder contents, **except these
   generated files** (they're big and regenerate with the scripts):
   - ❌ `models/hand_landmarker.task`
   - ❌ `models/gesture_model.pkl`
   - ❌ `data/dataset.csv`
3. Rename this file is optional. Commit message: `Initial commit: hand gesture controller ML model`

### Option B — Git command line

Install [Git for Windows](https://git-scm.com/download/win), then:

```powershell
cd "C:\Users\LAPTOP VALLEY\OneDrive\Documents\Default Project\hand-gesture-controller"
git init
git add .
git commit -m "🤚 Hand gesture controller: MediaPipe + RandomForest ML model"
git branch -M main
git remote add origin https://github.com/<your-username>/hand-gesture-controller.git
git push -u origin main
```

> With Git, the three generated files above are automatically excluded by `.gitignore`.

## 4️⃣ Make it look great (2 minutes)

- [ ] **Social preview:** repo → **Settings → General → Social preview → Edit**
      → upload `assets/social-preview.png` (1280×640, ready-made; this is the
      image shown when your repo link is shared anywhere).
- [ ] **Demo GIF:** record your screen while controlling the mouse with
      gestures (even 10–20 seconds), save it as `assets/demo.gif`, then
      uncomment the demo block at the top of `README.md` and commit again.
      This one thing makes the repo look 10× better.
- [ ] **Pin it:** on your GitHub profile → **Customize your pins** → pin this repo.

## 5️⃣ First commit message suggestions

Pick one (or use them for later commits):

- `✨ Initial commit: hand gesture controller (MediaPipe + RandomForest)`
- `📝 Add themed README with banner and badges`
- `🧠 Train RandomForest gesture classifier (63 landmark features)`
- `🎥 Add webcam data collection script`
