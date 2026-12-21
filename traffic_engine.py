"""Background inference, lightweight tracking, line crossing counts, and MJPEG output."""
from __future__ import annotations

import csv
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, Iterator, Optional, Tuple
from urllib.request import Request, urlopen

import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_CAMERA_PAGE = "https://www.1968services.tw/cam/n1-s-1k+000"
DEFAULT_CAMERA_MJPEG = "https://cctvn.freeway.gov.tw/abs2mjpg/bmjpg?camera=10110"
DEFAULT_CAMERA_SNAPSHOT = "https://c1.1968services.tw/cam/snapshot/n1-s-1k+000.jpg"
VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}
CLASS_COLORS = {"car": (66, 183, 245), "truck": (88, 203, 139), "bus": (182, 119, 255)}


@dataclass
class Track:
    track_id: int
    center: Tuple[int, int]
    label: str
    last_seen: int
    counted: bool = False


class CentroidTracker:
    """Small dependency-free tracker adequate for the classroom demo."""

    def __init__(self, max_distance: int = 80, max_missing: int = 12) -> None:
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: list[dict], frame_no: int) -> list[dict]:
        unused = set(self.tracks)
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        for detection in detections:
            cx, cy = detection["center"]
            label = detection["label"]
            best_id, best_distance = None, float("inf")
            for track_id in unused:
                track = self.tracks[track_id]
                if track.label != label:
                    continue
                distance = float(np.hypot(cx - track.center[0], cy - track.center[1]))
                if distance < self.max_distance and distance < best_distance:
                    best_id, best_distance = track_id, distance
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.tracks[best_id] = Track(best_id, (cx, cy), label, frame_no)
            else:
                track = self.tracks[best_id]
                detection["previous_y"] = track.center[1]
                track.center, track.last_seen = (cx, cy), frame_no
                unused.remove(best_id)
            detection["track_id"] = best_id
        self.tracks = {
            track_id: track
            for track_id, track in self.tracks.items()
            if frame_no - track.last_seen <= self.max_missing
        }
        return detections


class SnapshotCapture:
    """OpenCV-like reader for a periodically refreshed JPEG CCTV snapshot."""

    def __init__(self, url: str, refresh_seconds: float = 1.0) -> None:
        self.url = url
        self.refresh_seconds = refresh_seconds
        self.last_fetch = 0.0
        self.last_frame: Optional[np.ndarray] = None
        self.closed = False

    def isOpened(self) -> bool:
        return not self.closed

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        now = time.monotonic()
        if self.last_frame is not None and now - self.last_fetch < self.refresh_seconds:
            return True, self.last_frame.copy()
        try:
            request = Request(self.url, headers={"User-Agent": "TrafficDashboard/1.0"})
            with urlopen(request, timeout=8) as response:
                raw = response.read()
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return False, None
            self.last_frame, self.last_fetch = image, now
            return True, image.copy()
        except Exception:
            return False, None

    def release(self) -> None:
        self.closed = True


@dataclass
class StreamState:
    key: str
    title: str
    wanted_source: str
    fallback_source: str
    status: str = "STARTING"
    source_label: str = "Connecting"
    error: str = ""
    frame: Optional[np.ndarray] = None
    fps: float = 0.0
    frame_no: int = 0
    current: Counter = field(default_factory=Counter)
    passed: Counter = field(default_factory=Counter)
    direction: Counter = field(default_factory=Counter)
    history: Deque[int] = field(default_factory=lambda: deque(maxlen=60))
    tracker: CentroidTracker = field(default_factory=CentroidTracker)

    @property
    def current_total(self) -> int:
        return sum(self.current.values())

    @property
    def passed_total(self) -> int:
        return sum(self.passed.values())


class StreamWorker:
    stream_keys = ("a", "b")

    def __init__(self, video_path: Path, model_path: Path, camera_page: str,
                 camera_endpoint: str, confidence: float, count_line_ratio: float) -> None:
        self.video_path = video_path
        self.model_path = model_path
        self.camera_page = camera_page
        self.camera_endpoint = camera_endpoint or DEFAULT_CAMERA_MJPEG
        self.confidence = confidence
        self.count_line_ratio = count_line_ratio
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.model_ready = False
        self._thread: Optional[threading.Thread] = None
        self.streams = {
            "a": StreamState("a", "Stream A · traffic_demo.mp4", str(video_path), str(video_path)),
            "b": StreamState("b", "Stream B · 國道一號南向 1K+000", camera_endpoint or camera_page, str(video_path)),
        }
    def start(self) -> None:
        """Load YOLO before accepting MJPEG clients.

        This deliberately runs model construction in the Gunicorn worker's main
        thread.  On a small cloud CPU, loading it in a background thread while
        two clients continuously request placeholder JPEGs can starve PyTorch.
        """
        try:
            model = YOLO(str(self.model_path))
            self.model_ready = True
        except Exception as exc:  # render a readable dashboard if model setup fails
            with self.lock:
                for state in self.streams.values():
                    state.status, state.error = "ERROR", f"Model failed: {exc}"
                    state.frame = self._message_frame("Model unavailable", state.error)
            return
        self._thread = threading.Thread(
            target=self._run, args=(model,), name="traffic-inference", daemon=True
        )
        self._thread.start()

    def _open_capture(self, state: StreamState):
        """Open B's official MJPEG endpoint, then its official JPEG snapshot, then MP4."""
        if state.key == "b":
            capture = cv2.VideoCapture(self.camera_endpoint)
            first_ok, _ = capture.read() if capture.isOpened() else (False, None)
            if first_ok:
                state.source_label = "LIVE · official CCTV MJPEG"
                return capture, False
            capture.release()
            snapshot = SnapshotCapture(DEFAULT_CAMERA_SNAPSHOT)
            snapshot_ok, _ = snapshot.read()
            if snapshot_ok:
                state.source_label = "LIVE · official CCTV snapshot (1 s refresh)"
                state.error = "MJPEG unavailable; using official snapshot fallback."
                return snapshot, False
            state.error = "CCTV MJPEG and snapshot unavailable; using MP4 fallback."
        capture = cv2.VideoCapture(str(self.video_path))
        state.source_label = "MP4 · local fallback" if state.key == "b" else "MP4 · local file"
        return capture, True

    def _run(self, model: YOLO) -> None:
        captures: Dict[str, tuple[object, bool]] = {}
        previous_time = time.perf_counter()
        while not self.stop_event.is_set():
            for key, state in self.streams.items():
                if key not in captures:
                    captures[key] = self._open_capture(state)
                capture, looping_file = captures[key]
                ok, frame = capture.read()
                if not ok:
                    if looping_file:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = capture.read()
                    if not ok:
                        capture.release()
                        captures.pop(key, None)
                        with self.lock:
                            state.status, state.error = "RETRYING", "Frame read failed; reconnecting."
                        continue
                result = model.predict(frame, classes=list(VEHICLE_CLASSES), conf=self.confidence,
                                       imgsz=640, verbose=False)[0]
                rendered = self._annotate(state, frame, result)
                now = time.perf_counter()
                with self.lock:
                    state.fps = 1 / max(now - previous_time, 0.001)
                    state.status = "ONLINE"
                    state.frame = rendered
                previous_time = now
            time.sleep(0.001)
        for capture, _ in captures.values():
            capture.release()

    def _annotate(self, state: StreamState, frame: np.ndarray, result) -> np.ndarray:
        output = frame.copy()
        height, width = output.shape[:2]
        line_y = int(height * self.count_line_ratio)
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id not in VEHICLE_CLASSES:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({"box": (x1, y1, x2, y2), "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                                   "label": VEHICLE_CLASSES[class_id], "confidence": float(box.conf[0])})
        with self.lock:
            state.frame_no += 1
            detections = state.tracker.update(detections, state.frame_no)
            state.current = Counter(item["label"] for item in detections)
            state.history.append(state.current_total)
            for item in detections:
                track = state.tracker.tracks[item["track_id"]]
                previous_y = item.get("previous_y")
                if previous_y is not None and not track.counted:
                    if previous_y < line_y <= item["center"][1]:
                        state.passed[item["label"]] += 1
                        state.direction["down"] += 1
                        track.counted = True
                    elif previous_y > line_y >= item["center"][1]:
                        state.passed[item["label"]] += 1
                        state.direction["up"] += 1
                        track.counted = True
        cv2.line(output, (0, line_y), (width, line_y), (25, 224, 255), 2)
        cv2.putText(output, "COUNT LINE", (16, max(24, line_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, .6, (25, 224, 255), 2)
        for item in detections:
            x1, y1, x2, y2 = item["box"]
            color = CLASS_COLORS[item["label"]]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            text = f"{item['label']} #{item['track_id']} {item['confidence']:.2f}"
            cv2.putText(output, text, (x1, max(22, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
        return output

    @staticmethod
    def _message_frame(title: str, detail: str) -> np.ndarray:
        image = np.full((540, 960, 3), (22, 29, 42), dtype=np.uint8)
        cv2.putText(image, title, (45, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(image, detail[:100], (45, 290), cv2.FONT_HERSHEY_SIMPLEX, .55, (128, 179, 255), 1)
        return image

    def mjpeg(self, key: str) -> Iterator[bytes]:
        while not self.stop_event.is_set():
            with self.lock:
                frame = self.streams[key].frame
                image = frame.copy() if frame is not None else self._message_frame("Starting stream", "Loading YOLO model...")
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
            # While the model starts, do not consume a free cloud CPU by
            # repeatedly encoding the same placeholder at video-frame speed.
            time.sleep(0.5 if frame is None else 0.06)

    def snapshot(self) -> dict:
        with self.lock:
            output = {"generated_at": datetime.now().isoformat(timespec="seconds"), "streams": {}}
            for key, state in self.streams.items():
                output["streams"][key] = {
                    "title": state.title, "status": state.status, "source": state.source_label,
                    "error": state.error, "fps": round(state.fps, 1), "current": dict(state.current),
                    "current_total": state.current_total, "passed": dict(state.passed),
                    "passed_total": state.passed_total, "direction": dict(state.direction),
                    "history": list(state.history),
                }
            return output

    def reset_counts(self) -> None:
        with self.lock:
            for state in self.streams.values():
                state.passed.clear()
                state.direction.clear()
                for track in state.tracker.tracks.values():
                    track.counted = False

    def stop(self) -> None:
        self.stop_event.set()
