"""
SignSpeak - Flask Backend
Serves MJPEG stream + JSON status on port 8891.
Run inside Docker on Jetson Orin:
  python3 app.py
"""

import signal
import sys
from flask import Flask, Response, jsonify, request

from camera import SignSpeakCamera

app = Flask(__name__)
camera = SignSpeakCamera(camera_index=0)


# ------------------------------------------------------------------ #
# Routes                                                               #
# ------------------------------------------------------------------ #

def _mjpeg_generator():
    """Yield MJPEG frames as multipart/x-mixed-replace stream."""
    boundary = b"frame"
    while True:
        frame = camera.get_frame()
        if frame:
            yield (
                b"--" + boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint — embed as <img src='/video_feed'>."""
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/status")
def status():
    """
    JSON status polled every 200 ms by the frontend.
    Returns digit, confidence, typed_string, fps, landmarks_detected.
    """
    return jsonify(camera.get_status())


@app.route("/clear", methods=["POST"])
def clear():
    """Clear the typed string."""
    camera.clear_typed()
    return jsonify({"ok": True})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

def _shutdown(sig, frame):
    print("\nShutting down SignSpeak...")
    camera.stop()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print("Starting SignSpeak camera pipeline...")
    camera.start()

    print("Flask server starting on http://0.0.0.0:8891")
    app.run(host="0.0.0.0", port=8891, debug=False, threaded=True)
