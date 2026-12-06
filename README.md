# SignSpeak — ASL Digit Recognizer

**Edge AI · NVIDIA Jetson Orin · Real-Time Hand Gesture Recognition**

Real-time ASL digit recognizer (0–9) running fully offline on NVIDIA Jetson Orin. Uses MediaPipe Hands (21 keypoints) with a rule-based classifier — no neural network training required. Streams a live annotated video feed via a Flask MJPEG dashboard accessible from any browser over SSH.

---

## Demo

| Zone Clear | Digit Detected | Confidence |
|------------|---------------|------------|
| Hand in frame → 21-point skeleton drawn | Digit label appears instantly | Held 0.5s → appended to typed string |

---

## How It Works

1. **MediaPipe Hands** extracts 21 (x, y, z) landmarks per frame at ~30 FPS with GPU delegate
2. **5-bit finger extension** — each finger compared to its middle joint (thumb uses x-axis, others y-axis)
3. **2 geometric ratios** — thumb-to-index distance and index-to-pinky spread, normalized to bounding box
4. **Rule-based lookup** — 7-feature signature matched against fixed ASL digit table in <2 ms
5. **5-frame majority vote** smooths noise; **0.5 s dwell lock** (15 frames) confirms digit and appends to typed string
6. **Left-hand support** — x-coordinates flipped before classification

---

## Project Structure

```
SignSpeak-ASL-Digit-Recognizer/
├── backend/
│   ├── app.py          # Flask server — MJPEG stream + JSON API (port 8891)
│   ├── camera.py       # MediaPipe pipeline, frame capture, skeleton overlay
│   └── classifier.py   # Rule-based ASL classifier + DwellBuffer
├── frontend/
│   └── app.py          # Browser dashboard (live stream + typed string)
├── data/
│   └── clips/          # 30 evaluation clips (3 per digit)
├── results/
│   └── accuracy.csv    # Per-digit accuracy, FPS, false-trigger rate
├── requirements.txt
└── README.md
```

---

## Hardware & Software

| Component | Detail |
|-----------|--------|
| Edge device | NVIDIA Jetson Orin Developer Kit |
| Camera | USB webcam |
| Docker image | `nvcr.io/nvidia/l4t-ml:r36.2.0-py3` |
| Conda env | `yolo_gpu` (Python 3.10) |
| Hand model | MediaPipe Hands (pretrained, GPU delegate) |
| Libraries | MediaPipe, OpenCV, Flask, NumPy |

---

## Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/ManyaEleti/SignSpeak-ASL-Digit-Recognizer.git
cd SignSpeak-ASL-Digit-Recognizer
```

### 2. Install dependencies
```bash
pip3 install -r requirements.txt
```

### 3. Run the backend
```bash
cd backend
python3 app.py
```

### 4. Open in browser
Access from any device on the same network:
```
http://<jetson-ip>:8891
```

No monitor or X11 needed — works headlessly over SSH.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/video_feed` | GET | MJPEG live stream with skeleton overlay |
| `/status` | GET | JSON: digit, confidence, typed_string, fps |
| `/clear` | POST | Clear the typed string |
| `/health` | GET | Health check |

---

## Evaluation

- **30 video clips** — 3 per digit (0–9)
- 2 clips per digit used for threshold tuning
- 1 unseen clip per digit used for final accuracy test
- Metrics: per-digit accuracy, overall accuracy, false-trigger rate, FPS
- Results saved to `results/accuracy.csv`

---

## ASL Digit Reference

| Digit | Fingers Extended | Key Feature |
|-------|-----------------|-------------|
| 0 | Index, Middle, Ring, Pinky | Rounded O shape |
| 1 | Index only | Pointing up |
| 2 | Index + Middle | Peace sign |
| 3 | Thumb + Index + Middle | Three up |
| 4 | Index + Middle + Ring + Pinky | Four up, thumb tucked |
| 5 | All five | Open palm |
| 6 | Thumb + Index + Middle + Ring | Pinky tucked |
| 7 | Thumb + Index + Middle + Pinky | Ring tucked |
| 8 | Thumb + Index + Ring + Pinky | Middle tucked |
| 9 | Thumb + Index curled | Hook shape |

---

## Author

**Lakshmi Manya Eleti** — M.S. Data Science, UMBC  
[GitHub](https://github.com/ManyaEleti) · [LinkedIn](https://linkedin.com/in/lakshmi-manya-eleti-116142241)
