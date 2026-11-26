"""
scripts/live_camera_detection.py
================================
Real-time camera species detection using OpenCV.

Features:
  - Captures frames live from webcam / connected camera.
  - Automatically falls back to a simulated camera stream if no hardware webcam is connected.
  - Live HUD overlay with detected species, confidence score, bounding box, timestamp, and location.
  - Automatically logs detections to centralized SQLite database (data/wildlife_detections.db).
  - Press 's' to manually save an annotated snapshot to data/captures/.
  - Press 'q' or 'ESC' to exit.

Usage:
    python scripts/live_camera_detection.py
    python scripts/live_camera_detection.py --camera_index 0 --fps 15
    python scripts/live_camera_detection.py --simulate
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import argparse
from datetime import datetime

import cv2
import numpy as np

from src.pipeline.detector import WildlifeDetector


def run_simulated_stream(detector: WildlifeDetector, interval_sec: float = 2.0):
    """Simulate a continuous camera trap cycling through images when no webcam is present."""
    print("\n[SIMULATED CAMERA MODE ACTIVE]")
    print("Cycling through test/camera-trap images in data/splits/test...")
    print("Press CTRL+C in terminal or 'q' on the preview window to exit.\n")

    test_dir = Path("data/splits/test")
    imgs = list(test_dir.rglob("*.jpg")) + list(test_dir.rglob("*.png"))
    if not imgs:
        # Create a dummy colored image
        print("No test images found. Generating procedural simulated frame...")
        dummy = np.full((480, 640, 3), (120, 80, 40), dtype=np.uint8)
        imgs = [dummy]

    idx = 0
    while True:
        target = imgs[idx % len(imgs)]
        idx += 1

        res = detector.detect(target, location="Simulated Zone 01", camera_id="VIRTUAL-CAM-01")
        annotated = res["annotated_frame"]

        print(f"[{datetime.now().strftime('%H:%M:%S')}] Detected: {res['species'].upper():<10} | Conf: {res['confidence']}% | Latency: {res['latency_ms']}ms")

        # Try displaying window
        try:
            cv2.imshow("WildGuard AI — Live Camera Detection (Press 'q' to quit)", annotated)
            key = cv2.waitKey(int(interval_sec * 1000)) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                snap_path = f"data/captures/snapshot_{int(time.time())}.jpg"
                cv2.imwrite(snap_path, annotated)
                print(f"Snapshot saved to: {snap_path}")
        except Exception:
            # Headless / terminal-only environment
            time.sleep(interval_sec)


def main():
    parser = argparse.ArgumentParser(description="Live Camera Wildlife Species Detection")
    parser.add_argument("--camera_index", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--simulate", action="store_true", help="Force simulated stream from test images")
    parser.add_argument("--location", type=str, default="Ridge Crossing Trail", help="Camera location name")
    parser.add_argument("--camera_id", type=str, default="CAM-01", help="Camera identifier")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth", help="Model checkpoint")
    args = parser.parse_args()

    print("\n=======================================================")
    print(" WildGuard AI — Real-Time Camera Species Detection")
    print("=======================================================")

    detector = WildlifeDetector(checkpoint_path=args.checkpoint)

    if args.simulate:
        run_simulated_stream(detector)
        return

    # Attempt opening hardware camera
    print(f"Opening camera device index {args.camera_index}...")
    cap = cv2.VideoCapture(args.camera_index)

    if not cap.isOpened():
        print(f"Warning: Could not open camera at index {args.camera_index}.")
        print("Switching automatically to simulated camera stream mode...")
        run_simulated_stream(detector)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nCamera connected! Press 'q' or 'ESC' to exit, 's' to save snapshot.")

    prev_time = time.time()
    frame_count = 0
    cached_result = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from camera. Exiting...")
                break

            frame_count += 1
            # Run detection every 3 frames for optimal real-time performance on CPU
            if frame_count % 3 == 0 or cached_result is None:
                cached_result = detector.detect(
                    frame,
                    location=args.location,
                    camera_id=args.camera_id,
                )

            # Draw overlay with cached result
            annotated = detector.annotate_frame(
                frame,
                species=cached_result["species"],
                confidence=cached_result["confidence"] / 100.0,
                degraded=cached_result["degraded"],
                degraded_reason=cached_result["degraded_reason"],
                latency_ms=cached_result["latency_ms"],
                location=args.location,
                camera_id=args.camera_id,
            )

            # FPS counter
            cur_time = time.time()
            fps = 1.0 / (cur_time - prev_time) if (cur_time - prev_time) > 0 else 0
            prev_time = cur_time
            cv2.putText(annotated, f"FPS: {fps:.1f}", (annotated.shape[1] - 110, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow("WildGuard AI — Live Camera Detection", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                snap_path = f"data/captures/snapshot_{int(time.time())}_{cached_result['species']}.jpg"
                cv2.imwrite(snap_path, annotated)
                print(f"[SNAPSHOT SAVED] → {snap_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nCamera closed. All detections saved in data/wildlife_detections.db")


if __name__ == "__main__":
    main()
