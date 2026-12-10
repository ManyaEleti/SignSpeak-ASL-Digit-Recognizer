"""
SignSpeak - Dashboard entry point
Serves the browser dashboard on port 8891 and reuses the backend's routes
(/video_feed, /status, /clear, /health).

Run inside the Docker container on the Jetson:
    python3 frontend/app.py
Then open http://<jetson-ip>:8891 in any browser.
"""

import importlib.util
import os
import signal
import sys

from flask import send_from_directory

FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(os.path.dirname(FRONTEND_DIR), "backend")

# backend modules import each other by bare name (e.g. "from classifier import ...")
sys.path.insert(0, BACKEND_DIR)

_spec = importlib.util.spec_from_file_location(
    "signspeak_backend", os.path.join(BACKEND_DIR, "app.py")
)
backend = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backend)

app = backend.app
camera = backend.camera


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


def _shutdown(sig, frame):
    print("\nShutting down SignSpeak...")
    camera.stop()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print("Starting SignSpeak camera pipeline...")
    camera.start()

    print("Dashboard at http://0.0.0.0:8891")
    app.run(host="0.0.0.0", port=8891, debug=False, threaded=True)
