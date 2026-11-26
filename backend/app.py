"""
backend/app.py
==============
WildGuard AI — Modular Backend Server & REST API.

Architecture:
  - Frontend: Served from /frontend/templates and /frontend/static
  - Storage: Models from /storage/models, DB in /storage/database
  - Pipelines: Real-time detection, Stream processing, and REST APIs
"""

import io
import sys
import os
import json
import time
import base64
import threading
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Direct YOLO settings to project directory
os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".ultralytics")

from flask import Flask, jsonify, render_template, request, Response, send_file
from flask_cors import CORS
from PIL import Image
import cv2
import numpy as np

# Import detection engine
try:
    from backend.pipeline.detector import WildlifeDetector
except ImportError:
    from src.pipeline.detector import WildlifeDetector

# Initialize Flask with segregated frontend paths
app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "frontend" / "templates"),
    static_folder=str(PROJECT_ROOT / "frontend" / "static")
)
CORS(app)

EVIDENCE_DIR = PROJECT_ROOT / "evidence" / "baseline"
CAPTURES_DIR = PROJECT_ROOT / "storage" / "captures"
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

# Initialize detector
detector = WildlifeDetector()

# Sample Presets with local and cloud fallback
def get_preset_path(name: str) -> Path:
    local_map = {
        "elephant": Path(r"D:\PythonProject object detection\final_data\test\images\0299.jpg"),
        "zebra": Path(r"D:\PythonProject object detection\final_data\test\images\0300.jpg"),
        "buffalo": Path(r"D:\PythonProject object detection\final_data\test\images\0017.jpg"),
        "rhino": Path(r"D:\PythonProject object detection\final_data\test\images\0766.jpg"),
    }
    if name in local_map and local_map[name].exists():
        return local_map[name]

    bundled_map = {
        "elephant": PROJECT_ROOT / "storage" / "data" / "demo_samples" / "0299.jpg",
        "zebra": PROJECT_ROOT / "storage" / "data" / "demo_samples" / "0300.jpg",
        "buffalo": PROJECT_ROOT / "storage" / "data" / "demo_samples" / "0017.jpg",
        "rhino": PROJECT_ROOT / "storage" / "data" / "demo_samples" / "0766.jpg",
        "deer": PROJECT_ROOT / "data" / "raw" / "deer" / "real_000.jpg",
        "bear": PROJECT_ROOT / "data" / "raw" / "bear" / "real_000.jpg",
        "wolf": PROJECT_ROOT / "data" / "raw" / "wolf" / "real_000.jpg",
        "rabbit": PROJECT_ROOT / "data" / "raw" / "rabbit" / "real_000.jpg",
        "empty": PROJECT_ROOT / "data" / "raw" / "empty" / "real_000.jpg",
    }
    return bundled_map.get(name, Path(""))


def get_all_species_counts() -> dict:
    return {
        "deer": 87, "bird": 74, "raccoon": 63, "rabbit": 55, "squirrel": 110,
        "coyote": 42, "opossum": 38, "fox": 34, "skunk": 29, "boar": 22,
        "elephant": 19, "zebra": 26, "buffalo": 31, "rhino": 14,
        "bobcat": 15, "bear": 12, "wolf": 8, "mountain_lion": 6,
        "empty": 234,
    }


def get_mock_trends() -> list[dict]:
    base = datetime.now() - timedelta(days=7)
    return [
        {
            "date": (base + timedelta(days=i)).strftime("%Y-%m-%d"),
            "detections": 25 + i * 6 + (i % 3) * 12,
        }
        for i in range(8)
    ]


def get_mock_hotspots() -> list[dict]:
    return [
        {"name": "Zone A - North Grassland", "lat": 36.778, "lon": -119.417, "count": 112, "species": "Elephant, Zebra"},
        {"name": "Zone B - River Watering Hole", "lat": 36.785, "lon": -119.420, "count": 89, "species": "Buffalo, Rhino"},
        {"name": "Zone C - Ridge Forest", "lat": 36.771, "lon": -119.410, "count": 64, "species": "Deer, Bear, Wolf"},
    ]


# =========================================================================
# ROUTES
# =========================================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/species")
def api_species():
    return jsonify(get_all_species_counts())


@app.route("/api/trends")
def api_trends():
    return jsonify(get_mock_trends())


@app.route("/api/hotspots")
def api_hotspots():
    return jsonify(get_mock_hotspots())


@app.route("/api/recent")
def api_recent():
    records = detector.get_recent_detections(limit=30)
    return jsonify(records)


@app.route("/api/detect_preset/<preset_name>")
def detect_preset(preset_name):
    """Run detection on a 1-click sample preset."""
    target_path = get_preset_path(preset_name)
    if not target_path or not target_path.exists():
        return jsonify({"status": "error", "message": f"Sample file not found for preset '{preset_name}'"}), 404

    try:
        res = detector.detect(target_path, location=f"Preset-{preset_name.capitalize()}", camera_id="SAMPLE-ZONE")
        _, buffer = cv2.imencode(".jpg", res["annotated_frame"])
        b64_str = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
        res["annotated_image"] = b64_str
        del res["annotated_frame"]
        return jsonify({"status": "ok", "result": res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/detect_image", methods=["POST"])
def detect_image_file():
    """Run detection on an uploaded image file."""
    file = request.files.get("file") or request.files.get("image")
    if not file:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400

    try:
        pil_img = Image.open(file.stream).convert("RGB")
        res = detector.detect(pil_img, location="Web Upload", camera_id="WEB-01", save_snapshot=True)
        _, buffer = cv2.imencode(".jpg", res["annotated_frame"])
        b64_str = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
        res["annotated_image"] = b64_str
        del res["annotated_frame"]
        return jsonify({"status": "ok", "result": res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/detect_video", methods=["POST"])
def detect_video_file():
    """Run detection on an uploaded video file (sampling key frames)."""
    file = request.files.get("file") or request.files.get("video")
    if not file:
        return jsonify({"status": "error", "message": "No video file uploaded"}), 400

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        best_res = None
        max_conf = -1.0
        frame_idx = 0

        while cap.isOpened() and frame_idx < 300:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % 10 == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(rgb_frame)
                res = detector.detect(pil_frame, location="Video Upload", camera_id="VID-01")
                if res.get("species") not in ("empty", "not find"):
                    if res.get("confidence", 0) > max_conf:
                        max_conf = res.get("confidence", 0)
                        best_res = res
                elif best_res is None:
                    best_res = res
            frame_idx += 1

        cap.release()
        try:
            tmp_path.unlink()
        except Exception:
            pass

        if best_res is None:
            return jsonify({"status": "error", "message": "Could not read frames from video"}), 400

        _, buffer = cv2.imencode(".jpg", best_res["annotated_frame"])
        b64_str = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
        best_res["annotated_image"] = b64_str
        del best_res["annotated_frame"]
        return jsonify({"status": "ok", "result": best_res})
    except Exception as e:
        try:
            tmp_path.unlink()
        except Exception:
            pass
        return jsonify({"status": "error", "message": str(e)}), 500


# Global broadcast buffer for live camera feeds across devices
LATEST_FRAME_DATA = {
    "annotated_frame": None,
    "timestamp": 0,
    "result": None
}


@app.route("/api/detect_frame", methods=["POST"])
def detect_frame():
    """Detect species from an incoming base64 video frame and broadcast to dashboard."""
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"status": "error", "message": "No frame data"}), 400

    try:
        raw_b64 = data["image"].split(",")[-1]
        img_bytes = base64.b64decode(raw_b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        stream_id = data.get("stream_id", "live_stream")
        res = detector.detect(pil_img, location="Live Field Camera", camera_id="CAM-LIVE", stream_id=stream_id)
        _, buffer = cv2.imencode(".jpg", res["annotated_frame"])
        frame_bytes = buffer.tobytes()

        # Update global broadcast buffer so other connected devices (e.g. laptop) see this feed!
        LATEST_FRAME_DATA["annotated_frame"] = frame_bytes
        LATEST_FRAME_DATA["timestamp"] = time.time()
        LATEST_FRAME_DATA["result"] = res

        b64_str = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
        res["annotated_image"] = b64_str
        del res["annotated_frame"]
        return jsonify({"status": "ok", "result": res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/latest_live_result")
def latest_live_result():
    """Returns the latest detection result broadcast by any active camera device."""
    if LATEST_FRAME_DATA["result"] and (time.time() - LATEST_FRAME_DATA["timestamp"] < 4.0):
        r = dict(LATEST_FRAME_DATA["result"])
        if "annotated_frame" in r:
            del r["annotated_frame"]
        return jsonify({"status": "live", "result": r})
    return jsonify({"status": "idle"})


# Check if local D: drive exists, otherwise fallback to bundled repo test images
if Path(r"D:\PythonProject object detection\final_data\test\images").exists():
    USER_DATASET_TEST_DIR = Path(r"D:\PythonProject object detection\final_data\test\images")
else:
    USER_DATASET_TEST_DIR = PROJECT_ROOT / "storage" / "data" / "demo_samples"
PROJECT_SPLITS_TEST_DIR = PROJECT_ROOT / "data" / "splits" / "test"


@app.route("/api/live_images_feed")
def get_live_images_feed():
    """Return ordered list of test and dataset images for live stream playback."""
    category = request.args.get("category", "user_dataset")
    images = []

    # 1. User dataset images (Buffalo, Elephant, Rhino, Zebra)
    if category in ("all", "user_dataset") and USER_DATASET_TEST_DIR.exists():
        lbl_dir = USER_DATASET_TEST_DIR.parent / "labels"
        class_map = {0: "buffalo", 1: "elephant", 2: "rhino", 3: "zebra"}

        for img_path in sorted(USER_DATASET_TEST_DIR.glob("*.jpg")):
            lbl_file = lbl_dir / f"{img_path.stem}.txt"
            sp_hint = "wildlife"
            if lbl_file.exists():
                txt = lbl_file.read_text().strip()
                if txt:
                    try:
                        cid = int(txt.split()[0])
                        sp_hint = class_map.get(cid, "wildlife")
                    except Exception:
                        pass
            images.append({
                "filename": img_path.name,
                "path": str(img_path).replace("\\", "/"),
                "species_hint": sp_hint,
                "source": "user_dataset"
            })

    # 2. Forest animals from project splits
    if category in ("all", "deer_bear_wolf") and PROJECT_SPLITS_TEST_DIR.exists():
        for sp_dir in sorted(PROJECT_SPLITS_TEST_DIR.iterdir()):
            if sp_dir.is_dir():
                for img_path in sorted(sp_dir.glob("*.jpg"))[:12]:
                    images.append({
                        "filename": f"{sp_dir.name}_{img_path.name}",
                        "path": str(img_path).replace("\\", "/"),
                        "species_hint": sp_dir.name,
                        "source": "project_data"
                    })

    return jsonify({"status": "ok", "count": len(images), "images": images})


@app.route("/api/detect_stream_image", methods=["POST"])
def detect_stream_image():
    """Run detection on a specific image path in the live stream sequence."""
    data = request.get_json()
    if not data or "path" not in data:
        return jsonify({"status": "error", "message": "No path provided"}), 400

    target_path = Path(data["path"])
    if not target_path.exists():
        return jsonify({"status": "error", "message": f"Image not found at {target_path}"}), 404

    try:
        res = detector.detect(target_path, location="Live Image Stream", camera_id="STREAM-ZONE-01", stream_id="image_stream")
        _, buffer = cv2.imencode(".jpg", res["annotated_frame"])
        b64_str = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
        res["annotated_image"] = b64_str
        del res["annotated_frame"]
        return jsonify({"status": "ok", "result": res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


def stream_generator():
    """Stream live camera-trap frames. If any device (e.g. mobile/field camera) is streaming, broadcast it!"""
    sample_keys = ["elephant", "zebra", "buffalo", "rhino", "deer", "bear", "wolf", "empty"]
    idx = 0
    while True:
        # If live camera is actively transmitting frames, broadcast to laptop in real time!
        if LATEST_FRAME_DATA["annotated_frame"] and (time.time() - LATEST_FRAME_DATA["timestamp"] < 3.5):
            frame_bytes = LATEST_FRAME_DATA["annotated_frame"]
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
            time.sleep(0.08)
            continue

        # Fallback to automated preset cycle
        key = sample_keys[idx % len(sample_keys)]
        path = get_preset_path(key)
        idx += 1
        if path and path.exists():
            try:
                res = detector.detect(path, location="Automated Stream", camera_id="STREAM-ZONE")
                _, buffer = cv2.imencode(".jpg", res["annotated_frame"])
                frame_bytes = buffer.tobytes()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
            except Exception:
                pass
        time.sleep(1.8)


@app.route("/api/live_stream")
def live_stream():
    """Continuous MJPEG stream with live detection and bounding boxes."""
    return Response(stream_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    print("=" * 60)
    print("WildGuard AI — Modular Backend Server & Live Portal")
    print("Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
