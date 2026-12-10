# SignSpeak — ASL Digit Recognizer

**Edge AI · NVIDIA Jetson Orin · Real-time hand gesture recognition**

SignSpeak recognizes hand signs for the digits 0–9 from a live USB webcam, entirely on an NVIDIA Jetson Orin with no internet connection. MediaPipe Hands finds 21 hand keypoints, a rule-based classifier (no model training) maps them to a digit, and a Flask dashboard streams the annotated video and builds up a typed string in the browser.

## Screenshots

| Idle (no hand) | Digit 5 |
|---|---|
| ![No hand](screenshots/01_no_hand.jpg) | ![Digit 5](screenshots/02_digit_5_dashboard.jpg) |

| Digit 2 | Digit 1 |
|---|---|
| ![Digit 2](screenshots/03_digit_2_dashboard.jpg) | ![Digit 1](screenshots/04_digit_1_dashboard.jpg) |

## How it works

1. **MediaPipe Hands** returns 21 (x, y, z) landmarks per frame (running on the Jetson CPU).
2. **Finger states.** Five extension bits (thumb, index, middle, ring, pinky): each fingertip is compared with its middle joint (thumb on the x-axis, the others on the y-axis).
3. **Two geometric ratios.** Thumb-to-index distance and index-to-pinky spread, normalized to the hand's bounding box.
4. **Rule lookup.** The 7 features are matched against a fixed digit table. Frames scoring below 70% are rejected.
5. **Smoothing and dwell.** A 5-frame majority vote removes noise. A sign must be held for 15 frames to be confirmed, and then it is typed once per hold (the sign has to change, or the hand leave, before the same digit can be typed again).
6. **Left hand.** x-coordinates are mirrored before classification when MediaPipe reports a left hand.

## Project structure

```
backend/
  app.py          Flask routes: /video_feed, /status, /clear, /health
  camera.py       Camera thread, MediaPipe pipeline, skeleton overlay
  classifier.py   Rule-based classifier and dwell/smoothing buffer
frontend/
  app.py          Entry point: serves the dashboard and reuses the backend routes
  index.html      Dashboard (live feed, digit, confidence, typed string, FPS)
screenshots/
requirements.txt
```

## Hardware and software

| Component | Detail |
|---|---|
| Device | NVIDIA Jetson Orin Developer Kit |
| Camera | USB webcam (`/dev/video0`) |
| Container | `nvcr.io/nvidia/l4t-ml:r36.2.0-py3` (Python 3.10) |
| Hand model | MediaPipe Hands 0.10.18, pretrained, runs on CPU (XNNPACK) |
| Libraries | MediaPipe, OpenCV, NumPy (<2), Flask |

## Run it on the Jetson

Inside the container (the container already provides OpenCV and NumPy):

```bash
# one-time install into a separate folder so the container's own packages are untouched
python3 -m pip install --target signspeak-libs mediapipe==0.10.18 "numpy<2" "opencv-contrib-python<4.11" flask

# MediaPipe tries to import the container's TensorFlow, which clashes; make that import fail cleanly
mkdir -p signspeak-libs/tensorflow && echo "raise ModuleNotFoundError" > signspeak-libs/tensorflow/__init__.py
```

Start the dashboard (plug in the webcam first):

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=$PWD/signspeak-libs python3 frontend/app.py
```

The server listens on port 8891. If you reach the Jetson over SSH, forward the port with `ssh -L 8891:localhost:8891 <user>@<jetson-ip>` and open `http://localhost:8891`. To run only the API and raw video stream, start `backend/app.py` instead and open `/video_feed`.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Dashboard (frontend only) |
| `/video_feed` | GET | MJPEG stream with hand skeleton and digit label |
| `/status` | GET | JSON: digit, confidence, typed_string, fps, landmarks_detected |
| `/clear` | POST | Clear the typed string |
| `/health` | GET | Health check |

## Testing and results

Tested live on the Jetson against a plain background, one hand, palm toward the camera:

- **Digit recognition:** informal live test of all ten signs. Nine of ten (0, 1, 2, 4, 5, 6, 7, 8, 9) were recognized correctly. The sign for **3 was read as 4**. This is under investigation (see below). A formal per-digit accuracy table over recorded clips has not been run yet.
- **Speed:** about **11–14 FPS** end to end on the CPU (12.6 FPS in the screenshot above). The backend alone and the full dashboard run at about the same rate, so the camera and MediaPipe are the limit, not the web page.
- **API checks:** `/video_feed`, `/status`, `/clear` and `/health` verified, with the backend running on its own and with the dashboard.

## Known issues

- **3 is read as 4.** The finger pattern and ratios for 3 need tuning against real captures.
- **Frame rate.** MediaPipe runs on the CPU here, so FPS is well under 30. The 15-frame dwell therefore takes about 1.2 s rather than 0.5 s.
- **Repeated digits.** If hand detection drops for a few frames during a hold, the sign can be typed again.
- **Encoding.** The digit table is a simplified finger-extension encoding, which may differ from some ASL variants for a few digits.

## Author

**Lakshmi Manya Eleti** — M.S. Data Science, UMBC · [GitHub](https://github.com/ManyaEleti)
