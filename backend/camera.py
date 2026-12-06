"""
SignSpeak - Camera + MediaPipe pipeline
Captures frames, runs MediaPipe Hands, draws skeleton overlay.
"""

import threading
import time
import cv2
import mediapipe as mp
import numpy as np

from classifier import (
    landmarks_to_array,
    normalize_landmarks,
    classify,
    DwellBuffer,
)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class SignSpeakCamera:
    """
    Runs MediaPipe Hands in a background thread.
    Exposes:
      - get_frame()   → latest annotated JPEG bytes
      - get_status()  → dict with digit, confidence, typed_string, fps
    """

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._frame_bytes: bytes = b""
        self._status = {
            "digit": -1,
            "confidence": 0.0,
            "typed_string": "",
            "fps": 0.0,
            "landmarks_detected": False,
        }
        self._running = False
        self._thread: threading.Thread | None = None
        self._dwell = DwellBuffer(vote_window=5, dwell_frames=15)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def get_frame(self) -> bytes:
        with self._lock:
            return self._frame_bytes

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def clear_typed(self):
        with self._lock:
            self._status["typed_string"] = ""

    # ------------------------------------------------------------------ #
    # Internal pipeline                                                    #
    # ------------------------------------------------------------------ #

    def _run(self):
        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        fps_timer = time.time()
        frame_count = 0

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        ) as hands:

            while self._running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)  # mirror so it feels natural
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                digit = -1
                confidence = 0.0
                landmarks_detected = False

                if result.multi_hand_landmarks and result.multi_handedness:
                    hl = result.multi_hand_landmarks[0]
                    handedness = result.multi_handedness[0].classification[0].label
                    is_left = handedness == "Left"

                    # Draw skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hl,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    lms = landmarks_to_array(hl)
                    lms_norm = normalize_landmarks(lms, is_left=is_left)
                    digit_raw, confidence = classify(lms_norm)
                    confirmed = self._dwell.update(digit_raw)
                    landmarks_detected = True

                    if confirmed != -1:
                        digit = confirmed
                        with self._lock:
                            self._status["typed_string"] += str(confirmed)
                    else:
                        digit = digit_raw  # show current candidate even before confirm

                    # Draw label on frame
                    label = f"Digit: {digit_raw}" if digit_raw != -1 else "..."
                    conf_pct = int(confidence * 100)
                    cv2.putText(
                        frame, f"{label}  {conf_pct}%",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2,
                    )
                else:
                    self._dwell.update(-1)
                    cv2.putText(
                        frame, "No hand", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
                    )

                # FPS counter
                frame_count += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_timer = time.time()
                    with self._lock:
                        self._status["fps"] = round(fps, 1)

                cv2.putText(
                    frame,
                    f"FPS: {self._status['fps']}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
                )

                # Encode to JPEG
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                jpeg = buf.tobytes()

                with self._lock:
                    self._frame_bytes = jpeg
                    self._status["digit"] = digit
                    self._status["confidence"] = round(confidence, 3)
                    self._status["landmarks_detected"] = landmarks_detected

        cap.release()
