"""
scripts/detect_video.py
=======================
Wildlife species detection, tracking, and HUD annotation for camera-trap video footage.

Usage:
    # Process video and save annotated MP4
    python scripts/detect_video.py --video path/to/wildlife.mp4

    # Process with custom output and live preview window
    python scripts/detect_video.py --video path/to/wildlife.mp4 --output data/captures/result.mp4 --preview

    # Fast processing (process every 2nd frame)
    python scripts/detect_video.py --video path/to/wildlife.mp4 --stride 2
"""

import sys
import os
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Direct YOLO settings to project directory
os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".ultralytics")

import cv2
import numpy as np

from src.pipeline.detector import WildlifeDetector


def process_video(
    video_path: str,
    output_path: str = None,
    stride: int = 1,
    preview: bool = False,
    confidence_thresh: float = 0.50,
    checkpoint: str = "models/best_model.pth",
):
    video_file = Path(video_path)
    if not video_file.exists():
        print(f"Error: Video file not found at '{video_path}'")
        return None

    if output_path is None:
        out_dir = PROJECT_ROOT / "data" / "captures"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / f"annotated_{video_file.stem}.mp4")

    print("\n" + "=" * 65)
    print(" WildGuard AI — Camera-Trap Video Species Detector")
    print("=" * 65)
    print(f"Source Video     : {video_file.name}")
    print(f"Output Target    : {output_path}")
    print(f"Frame Stride     : Every {stride} frame(s)")
    print(f"Preview Window   : {'Enabled' if preview else 'Disabled'}")
    print("=" * 65 + "\n")

    detector = WildlifeDetector(checkpoint_path=checkpoint)

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        print(f"Error: Could not open video stream for '{video_file}'")
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_fps = fps / stride
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, out_fps, (width, height))

    frame_idx = 0
    processed_count = 0
    species_counter = Counter()
    latencies = []
    t_start = time.perf_counter()

    last_detection = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % stride != 0:
                continue

            t0 = time.perf_counter()
            # Run species detection on frame
            result = detector.detect(
                frame,
                location=f"VideoZone-{video_file.stem[:8]}",
                camera_id="VID-01",
                save_snapshot=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            processed_count += 1

            species = result["species"]
            conf = result["confidence"]
            species_counter[species] += 1
            last_detection = result

            annotated_frame = result["annotated_frame"]

            # Add frame counter badge in top-right HUD
            hud_info = f"Frame {frame_idx}/{total_frames} | {1000.0/elapsed_ms:.1f} FPS"
            cv2.putText(
                annotated_frame,
                hud_info,
                (width - 240, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 210, 220),
                1,
                cv2.LINE_AA,
            )

            writer.write(annotated_frame)

            if preview:
                cv2.imshow("WildGuard AI - Video Detection HUD (Press 'q' to stop)", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nProcessing interrupted by user.")
                    break

            if processed_count % 15 == 0 or processed_count == 1:
                progress_pct = (frame_idx / total_frames) * 100 if total_frames > 0 else 0.0
                print(
                    f"[{progress_pct:5.1f}%] Frame {frame_idx:04d}/{total_frames} | "
                    f"Detected: {species.upper():<14} ({conf:.1f}%) | Latency: {elapsed_ms:.1f}ms"
                )

    finally:
        cap.release()
        writer.release()
        if preview:
            cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    avg_latency = np.mean(latencies) if latencies else 0.0
    effective_fps = processed_count / total_time if total_time > 0 else 0.0

    print("\n" + "=" * 65)
    print(" Video Processing Complete!")
    print("=" * 65)
    print(f"Total Frames Processed : {processed_count} / {total_frames}")
    print(f"Total Processing Time  : {total_time:.2f} seconds ({effective_fps:.1f} FPS)")
    print(f"Average Latency        : {avg_latency:.1f} ms / frame")
    print("\nWildlife Encounters Summary:")
    for sp, cnt in species_counter.most_common():
        pct = (cnt / processed_count) * 100 if processed_count > 0 else 0
        print(f"  • {sp.capitalize():<14}: {cnt:4d} frames ({pct:5.1f}%)")

    print(f"\n✓ Saved annotated video to: {output_path}")
    print("✓ All detections recorded in database: data/wildlife_detections.db\n")

    return {
        "output_video": output_path,
        "processed_frames": processed_count,
        "species_counts": dict(species_counter),
        "avg_latency_ms": round(float(avg_latency), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Wildlife Camera-Trap Video Detection & Tracking")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file (.mp4, .avi, etc.)")
    parser.add_argument("--output", type=str, default=None, help="Path to save annotated output video")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame (default: 1)")
    parser.add_argument("--preview", action="store_true", help="Display real-time OpenCV playback HUD")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth", help="Model weights checkpoint")
    args = parser.parse_args()

    process_video(
        video_path=args.video,
        output_path=args.output,
        stride=args.stride,
        preview=args.preview,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
