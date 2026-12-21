"""Flask dashboard for two-source highway vehicle counting."""
from __future__ import annotations

import atexit
import os
from pathlib import Path

from flask import Flask, Response, jsonify, render_template

from traffic_engine import DEFAULT_CAMERA_MJPEG, DEFAULT_CAMERA_PAGE, StreamWorker

BASE_DIR = Path(__file__).resolve().parent


def make_worker() -> StreamWorker:
    camera_endpoint = os.getenv("CAMERA_STREAM_URL", DEFAULT_CAMERA_MJPEG).strip()
    return StreamWorker(
        video_path=BASE_DIR / "traffic_demo.mp4",
        model_path=BASE_DIR / "yolov8n.onnx",
        camera_page=DEFAULT_CAMERA_PAGE,
        camera_endpoint=camera_endpoint,
        confidence=float(os.getenv("YOLO_CONFIDENCE", "0.35")),
        count_line_ratio=float(os.getenv("COUNT_LINE_RATIO", "0.60")),
        inference_size=int(os.getenv("YOLO_IMAGE_SIZE", "320")),
        prefer_snapshot=os.getenv("CLOUD_MODE", "").lower() == "true",
    )


app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
worker = make_worker()
# Windows multiprocessing imports app.py again in the inference child.  Do not
# start a second Flask worker during that bootstrap import.
if __name__ != "__mp_main__":
    worker.start()


@app.get("/")
def index():
    return render_template("index.html", camera_page=DEFAULT_CAMERA_PAGE)


@app.get("/video/<stream_key>")
def video(stream_key: str):
    if stream_key not in worker.stream_keys:
        return ("Unknown stream", 404)
    return Response(
        worker.mjpeg(stream_key),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def status():
    return jsonify(worker.snapshot())


@app.post("/api/reset")
def reset():
    worker.reset_counts()
    return jsonify({"ok": True})


@app.get("/health")
def health():
    return jsonify({"ok": True, "model_ready": worker.model_ready})


@atexit.register
def _shutdown_worker() -> None:
    worker.stop()


if __name__ == "__main__":
    # debug=False prevents Flask's reloader from starting duplicate YOLO workers.
    # Render supplies PORT and requires the service to listen beyond localhost.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False, threaded=True)
