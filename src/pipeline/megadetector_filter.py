"""
src/pipeline/megadetector_filter.py
====================================
Empty-frame filter using MegaDetector v5a (CPU-compatible).

MegaDetector detects animals, persons and vehicles. Images with no
detections above the confidence threshold are classified as "empty".

Implements:
  - FR-1  Dataset ingestion with quality gates
  - FR-8  Degraded-mode detection (NT-1, NT-2, NT-5)
  - KPI-2 Empty-frame filter accuracy measurement

Usage:
    python src/pipeline/megadetector_filter.py \\
        --input data/raw \\
        --output data/processed \\
        --threshold 0.1

Reference: https://github.com/microsoft/CameraTraps/blob/main/megadetector.md
"""

import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from PIL import Image
from loguru import logger


# ------------------------------------------------------------------ #
# Detection record
# ------------------------------------------------------------------ #
@dataclass
class Detection:
    image_path: str
    is_empty: bool
    max_confidence: float
    num_detections: int
    categories: list[str]
    processing_time_ms: float
    degraded: bool = False          # NT-1/NT-2: triggered degraded mode
    degraded_reason: Optional[str] = None


# ------------------------------------------------------------------ #
# MegaDetector wrapper (CPU-compatible)
# ------------------------------------------------------------------ #
class MegaDetectorWrapper:
    """
    Wraps Microsoft MegaDetector v5a for empty-frame filtering.
    
    If MegaDetector weights are not available, falls back to a lightweight
    heuristic (image statistics based) to allow pipeline validation on CPU.
    
    Principal tool as specified in AC-4.
    """

    CATEGORY_MAP = {1: "animal", 2: "person", 3: "vehicle"}

    def __init__(self, threshold: float = 0.1, model_path: Optional[str] = None):
        self.threshold = threshold
        self.model = None
        self._load_model(model_path)

    def _load_model(self, model_path: Optional[str]) -> None:
        """Load MegaDetector; fall back to heuristic if unavailable."""
        try:
            from PytorchWildlife.models import detection as pw_detection  # type: ignore
            self.model = pw_detection.MegaDetectorV5(device="cpu", pretrained=True)
            logger.success("MegaDetector v5 loaded via PytorchWildlife")
            self._use_heuristic = False
        except ImportError:
            logger.warning(
                "PytorchWildlife not installed. "
                "Falling back to statistical heuristic for pipeline validation. "
                "Install via: pip install PytorchWildlife"
            )
            self._use_heuristic = True

    def _heuristic_detect(self, img_array: np.ndarray) -> tuple[float, int]:
        """
        Statistical heuristic for offline / no-weight testing.
        Uses image variance and edge density as animal-presence proxy.
        Returns (max_confidence, num_detections).
        """
        gray = np.mean(img_array, axis=2) if img_array.ndim == 3 else img_array
        variance = float(np.var(gray))
        # High variance → likely animal/content; low variance → likely empty
        confidence = min(1.0, variance / 5000.0)
        num_det = 1 if confidence > self.threshold else 0
        return confidence, num_det

    def _validate_image(self, img: Image.Image, path: Path) -> Optional[str]:
        """
        Geometry and quality gate (NFR-3, NT-2, NT-5).
        Returns degraded reason or None if OK.
        """
        w, h = img.size
        # NT-5: geometry inconsistency check
        if w < 10 or h < 10:
            return "image_too_small"
        # NT-2: night / very dark image detection
        arr = np.array(img.convert("L"))
        mean_lum = float(np.mean(arr))
        if mean_lum < 15:
            return "night_or_extremely_dark"
        # NT-2: blurred / low-variance / flat / occluded image detection
        var_lum = float(np.var(arr))
        if var_lum < 10.0:
            return "blurred_or_low_contrast"
        from PIL import ImageFilter
        blurred = img.filter(ImageFilter.FIND_EDGES)
        edge_var = float(np.var(np.array(blurred.convert("L"))))
        if edge_var < 10.0:
            return "possibly_blurred"
        return None

    def detect(self, img_path: Path) -> Detection:
        """Run MegaDetector (or heuristic) on a single image."""
        t0 = time.perf_counter()

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            return Detection(
                image_path=str(img_path),
                is_empty=True,
                max_confidence=0.0,
                num_detections=0,
                categories=[],
                processing_time_ms=0.0,
                degraded=True,
                degraded_reason=f"corrupt_image: {e}",
            )

        # Quality gate (NFR-3)
        degraded_reason = self._validate_image(img, img_path)
        degraded = degraded_reason is not None

        img_array = np.array(img)

        if self._use_heuristic:
            max_conf, num_det = self._heuristic_detect(img_array)
            categories = ["animal"] if num_det > 0 else []
        else:
            # Real MegaDetector inference
            results = self.model.single_image_detection(
                img, img_path=str(img_path), det_conf_thres=self.threshold
            )
            detections = results.get("detections", {})
            boxes = getattr(detections, "xyxy", [])
            confs = getattr(detections, "conf", [])
            cls_ids = getattr(detections, "cls", [])
            num_det = len(boxes)
            max_conf = float(max(confs.tolist(), default=[0.0])) if len(confs) else 0.0
            categories = [
                self.CATEGORY_MAP.get(int(c), "unknown")
                for c in (cls_ids.tolist() if len(cls_ids) else [])
            ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        is_empty = (num_det == 0) or (max_conf < self.threshold)

        return Detection(
            image_path=str(img_path),
            is_empty=is_empty,
            max_confidence=max_conf,
            num_detections=num_det,
            categories=list(set(categories)),
            processing_time_ms=elapsed_ms,
            degraded=degraded,
            degraded_reason=degraded_reason,
        )


# ------------------------------------------------------------------ #
# Filter pipeline
# ------------------------------------------------------------------ #
class EmptyFrameFilter:
    """
    Runs MegaDetector over all images in input_dir,
    writes non-empty images to output_dir, and produces
    a filtering report for KPI-2 and evidence (D2).
    """

    def __init__(self, detector: MegaDetectorWrapper,
                 input_dir: Path, output_dir: Path):
        self.detector = detector
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[Detection] = []

    def _get_all_images(self) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        return [p for p in self.input_dir.rglob("*") if p.suffix.lower() in exts]

    def run(self, max_images: Optional[int] = None) -> dict:
        images = self._get_all_images()
        if max_images:
            images = images[:max_images]

        logger.info(f"Processing {len(images)} images from {self.input_dir}")
        latencies = []

        from tqdm import tqdm
        for img_path in tqdm(images, desc="MegaDetector"):
            det = self.detector.detect(img_path)
            self.results.append(det)
            latencies.append(det.processing_time_ms)

            if not det.is_empty:
                # Preserve relative directory structure
                rel = img_path.relative_to(self.input_dir)
                dest = self.output_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                import shutil
                shutil.copy2(img_path, dest)

            if det.degraded:
                logger.warning(
                    f"[DEGRADED] {img_path.name}: {det.degraded_reason}"
                )

        return self._build_report(latencies)

    def _build_report(self, latencies: list[float]) -> dict:
        total = len(self.results)
        empty = sum(1 for r in self.results if r.is_empty)
        non_empty = total - empty
        degraded = sum(1 for r in self.results if r.degraded)

        lats = sorted(latencies) if latencies else [0]
        p50 = lats[int(len(lats) * 0.50)]
        p95 = lats[int(len(lats) * 0.95)]
        p99 = lats[min(int(len(lats) * 0.99), len(lats) - 1)]

        report = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "total_images": total,
            "empty_frames": empty,
            "non_empty_frames": non_empty,
            "empty_frame_ratio": round(empty / total, 4) if total > 0 else 0,
            "degraded_frames": degraded,
            "latency_ms": {"p50": p50, "p95": p95, "p99": p99},
            "kpi_2_note": "empty_frame_filter_accuracy measured in evaluate.py vs ground truth",
        }

        # Save report
        report_path = self.output_dir / "filter_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        # Save all detections
        detections_path = self.output_dir / "detections.json"
        with open(detections_path, "w") as f:
            json.dump([asdict(r) for r in self.results], f, indent=2)

        logger.success(f"Filter report → {report_path}")
        logger.info(
            f"Results: {total} total | {empty} empty | "
            f"{non_empty} non-empty | {degraded} degraded"
        )
        logger.info(f"Latency p50={p50:.1f}ms p95={p95:.1f}ms p99={p99:.1f}ms")
        return report


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #
def main():
    parser = argparse.ArgumentParser(description="MegaDetector empty-frame filter")
    parser.add_argument("--input", type=Path, default=Path("data/raw"),
                        help="Input directory containing camera-trap images")
    parser.add_argument("--output", type=Path, default=Path("data/processed"),
                        help="Output directory for non-empty frames")
    parser.add_argument("--threshold", type=float, default=0.1,
                        help="MegaDetector confidence threshold")
    parser.add_argument("--max_images", type=int, default=None,
                        help="Limit number of images processed (for testing)")
    args = parser.parse_args()

    detector = MegaDetectorWrapper(threshold=args.threshold)
    pipeline = EmptyFrameFilter(detector, args.input, args.output)
    report = pipeline.run(max_images=args.max_images)

    print("\n=== Filter Report ===")
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
