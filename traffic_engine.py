"""Background inference, lightweight tracking, line crossing counts, and MJPEG output."""
from __future__ import annotations

import csv
import multiprocessing as mp
import os
import queue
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


class YoloOnnxDetector:
    """Small OpenCV-DNN YOLOv8 runtime for low-resource cloud deployment."""

    def __init__(self, model_path: Path, image_size: int = 320) -> None:
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.image_size = image_size

    def predict(self, frame: np.ndarray, confidence: float) -> list[dict]:
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, scalefactor=1 / 255.0, size=(self.image_size, self.image_size),
            swapRB=True, crop=False,
        )
        self.net.setInput(blob)
        output = self.net.forward()[0].T  # YOLOv8 ONNX: 84 x 2100 -> 2100 x 84
        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        for row in output:
            class_id = int(np.argmax(row[4:]))
            score = float(row[4 + class_id])
            if class_id not in VEHICLE_CLASSES or score < confidence:
                continue
            cx, cy, box_w, box_h = row[:4]
            x = int((cx - box_w / 2) * width / self.image_size)
            y = int((cy - box_h / 2) * height / self.image_size)
            w = int(box_w * width / self.image_size)
            h = int(box_h * height / self.image_size)
            boxes.append([x, y, w, h])
            scores.append(score)
            class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, 0.45)
        detections: list[dict] = []
        for index in np.array(indices).reshape(-1):
            x, y, w, h = boxes[int(index)]
            detections.append({
                "box": (max(0, x), max(0, y), min(width - 1, x + w), min(height - 1, y + h)),
                "center": (x + w // 2, y + h // 2),
                "label": VEHICLE_CLASSES[class_ids[int(index)]],
                "confidence": scores[int(index)],
            })
        return detections


def inference_process(model_path: str, image_size: int, confidence: float, tasks, results) -> None:
    """Run OpenCV DNN outside Flask's process so CPU inference cannot block HTTP."""
    try:
        detector = YoloOnnxDetector(Path(model_path), image_size)
        results.put(("ready",))
    except Exception as exc:
        results.put(("error", str(exc)))
        return
    while True:
        try:
            item = tasks.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            return
        key, frame = item
        try:
            results.put(("result", key, frame, detector.predict(frame, confidence)))
        except Exception as exc:
            results.put(("stream_error", key, str(exc)))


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
                 camera_endpoint: str, confidence: float, count_line_ratio: float,
                 inference_size: int = 320, prefer_snapshot: bool = False) -> None:
        self.video_path = video_path
        self.model_path = model_path
        self.camera_page = camera_page
        self.camera_endpoint = camera_endpoint or DEFAULT_CAMERA_MJPEG
        self.confidence = confidence
        self.count_line_ratio = count_line_ratio
        self.inference_size = inference_size
        self.prefer_snapshot = prefer_snapshot
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.model_ready = False
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[mp.Process] = None
        self._tasks = None
        self._results = None
        self.streams = {
            "a": StreamState("a", "Stream A · traffic_demo.mp4", str(video_path), str(video_path)),
            "b": StreamState("b", "Stream B · 國道一號南向 1K+000", camera_endpoint or camera_page, str(video_path)),
        }
    def start(self) -> None:
        """Start capture in Flask and DNN inference in a separate process."""
        context = mp.get_context("fork" if os.name != "nt" else "spawn")
        self._tasks = context.Queue(maxsize=2)
        self._results = context.Queue(maxsize=4)
        self._process = context.Process(
            target=inference_process,
            args=(str(self.model_path), self.inference_size, self.confidence, self._tasks, self._results),
            daemon=True,
        )
        self._process.start()
        self._thread = threading.Thread(target=self._run, name="traffic-capture", daemon=True)
        self._thread.start()

    def _open_capture(self, state: StreamState):
        """Open B's official MJPEG endpoint, then its official JPEG snapshot, then MP4."""
        if state.key == "b":
            if not self.prefer_snapshot:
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
                state.error = "Cloud mode uses the official snapshot to keep the web service responsive."
                return snapshot, False
            state.error = "CCTV MJPEG and snapshot unavailable; using MP4 fallback."
        capture = cv2.VideoCapture(str(self.video_path))
        state.source_label = "MP4 · local fallback" if state.key == "b" else "MP4 · local file"
        return capture, True

    def _apply_result(self, state: StreamState, frame: np.ndarray, detections: list[dict]) -> None:
        rendered = self._annotate(state, frame, detections)
        with self.lock:
            state.status = "ONLINE"
            state.frame = rendered

    def _read_results(self) -> None:
        if self._results is None:
            return
        while True:
            try:
                item = self._results.get_nowait()
            except queue.Empty:
                return
            kind = item[0]
            if kind == "ready":
                self.model_ready = True
            elif kind == "error":
                with self.lock:
                    for state in self.streams.values():
                        state.status, state.error = "ERROR", f"Model failed: {item[1]}"
            elif kind == "stream_error":
                with self.lock:
                    self.streams[item[1]].error = f"Inference failed: {item[2]}"
            elif kind == "result":
                self._apply_result(self.streams[item[1]], item[2], item[3])

    def _run(self) -> None:
        captures: Dict[str, tuple[object, bool]] = {}
        last_submit: Dict[str, float] = {key: 0.0 for key in self.streams}
        while not self.stop_event.is_set():
            self._read_results()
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
                with self.lock:
                    if state.status != "ONLINE":
                        state.status = "PROCESSING" if self.model_ready else "STARTING"
                    state.frame = frame.copy()
                # One frame every two seconds is enough for the free-tier demo.
                if self.model_ready and self._tasks is not None and time.monotonic() - last_submit[key] >= 2:
                    try:
                        # Do not pickle full-HD images into the process queue.
                        # A 320x180 analysis frame is sufficient for the demo
                        # and keeps the web worker responsive on free CPU.
                        analysis_frame = cv2.resize(frame, (320, 180))
                        self._tasks.put_nowait((key, analysis_frame))
                        last_submit[key] = time.monotonic()
                    except queue.Full:
                        pass
            # Cloud display needs only a few refreshed frames per second.
            # Yield generously so Flask can answer browser and health requests.
            time.sleep(0.4)
        for capture, _ in captures.values():
            capture.release()

    def _annotate(self, state: StreamState, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        output = frame.copy()
        height, width = output.shape[:2]
        line_y = int(height * self.count_line_ratio)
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
        if self._tasks is not None:
            try:
                self._tasks.put_nowait(None)
            except queue.Full:
                pass
        if self._process is not None and self._process.is_alive():
            self._process.terminate()
