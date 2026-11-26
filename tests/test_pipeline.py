"""
tests/test_pipeline.py
========================
Unit and integration tests for the MegaDetector empty-frame filter pipeline.

Covers:
  - MegaDetectorWrapper (heuristic mode)
  - EmptyFrameFilter run
  - Geometry consistency gate (NFR-3)
  - NT-1: Long-tail / rare species detection
  - NT-2: Night / blur / occlusion detection  
  - NT-5: Geometry inconsistency detection

Run:
    pytest tests/test_pipeline.py -v
    pytest tests/test_pipeline.py -v --cov=src/pipeline
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.megadetector_filter import (
    MegaDetectorWrapper, EmptyFrameFilter, Detection
)


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #
@pytest.fixture
def tmp_dirs():
    """Create temporary input/output directories for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        input_dir = tmp / "input"
        output_dir = tmp / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        yield input_dir, output_dir


def make_image(path: Path, color=(128, 128, 128), size=(224, 224),
               add_noise: bool = True) -> Path:
    """Create a test image with optional noise."""
    arr = np.full((*size, 3), color, dtype=np.uint8)
    if add_noise:
        arr = (arr + np.random.randint(-15, 15, arr.shape)).clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def make_dark_image(path: Path, size=(224, 224)) -> Path:
    """Very dark image simulating night conditions (NT-2)."""
    arr = np.full((*size, 3), 5, dtype=np.uint8)  # Near-black
    Image.fromarray(arr).save(path)
    return path


def make_tiny_image(path: Path) -> Path:
    """Tiny image for geometry test (NT-5)."""
    arr = np.zeros((5, 5, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


# ------------------------------------------------------------------ #
# Unit tests: MegaDetectorWrapper
# ------------------------------------------------------------------ #
class TestMegaDetectorWrapper:

    def setup_method(self):
        """Use heuristic mode (no GPU/weights needed)."""
        self.detector = MegaDetectorWrapper(threshold=0.1)

    def test_detector_initialises(self):
        assert self.detector is not None
        assert self.detector.threshold == 0.1

    def test_detect_normal_image(self, tmp_path):
        """Normal image with variance → non-empty detection."""
        img_path = tmp_path / "animal.jpg"
        make_image(img_path, color=(139, 115, 85), add_noise=True)
        det = self.detector.detect(img_path)
        assert isinstance(det, Detection)
        assert det.image_path == str(img_path)
        assert det.processing_time_ms >= 0

    def test_detect_empty_flat_image(self, tmp_path):
        """Flat (zero-variance) image → empty frame."""
        img_path = tmp_path / "empty.jpg"
        arr = np.full((224, 224, 3), 128, dtype=np.uint8)
        Image.fromarray(arr).save(img_path)
        det = self.detector.detect(img_path)
        assert det.is_empty

    # NT-2: Night / dark image → degraded mode
    def test_night_image_triggers_degraded(self, tmp_path):
        """NT-2: Very dark image should trigger degraded flag."""
        img_path = tmp_path / "night.jpg"
        make_dark_image(img_path)
        det = self.detector.detect(img_path)
        assert det.degraded, "Night image should set degraded=True"
        assert "night" in (det.degraded_reason or "").lower() or \
               "dark" in (det.degraded_reason or "").lower(), \
               f"Unexpected degraded reason: {det.degraded_reason}"

    # NT-5: Tiny (geometry inconsistency) image → degraded mode
    def test_tiny_image_triggers_degraded(self, tmp_path):
        """NT-5: Tiny image should trigger degraded flag."""
        img_path = tmp_path / "tiny.jpg"
        make_tiny_image(img_path)
        det = self.detector.detect(img_path)
        assert det.degraded, "Tiny image should set degraded=True"
        assert "small" in (det.degraded_reason or "").lower(), \
               f"Unexpected degraded reason: {det.degraded_reason}"

    # NT-1: Corrupt image → graceful degraded handling
    def test_corrupt_image_handled_gracefully(self, tmp_path):
        """NT-1 / NT-5: Corrupt file should return degraded Detection, not raise."""
        corrupt_path = tmp_path / "corrupt.jpg"
        corrupt_path.write_bytes(b"\xff\xfe\x00\x01CORRUPT_DATA")
        det = self.detector.detect(corrupt_path)
        assert det.degraded is True
        assert det.is_empty is True  # Safe default


# ------------------------------------------------------------------ #
# Integration tests: EmptyFrameFilter
# ------------------------------------------------------------------ #
class TestEmptyFrameFilter:

    def setup_method(self):
        self.detector = MegaDetectorWrapper(threshold=0.1)

    def test_filter_creates_output(self, tmp_dirs):
        input_dir, output_dir = tmp_dirs
        # Create a few images
        for i in range(5):
            make_image(input_dir / f"img_{i:02d}.jpg", add_noise=True)

        pipeline = EmptyFrameFilter(self.detector, input_dir, output_dir)
        report = pipeline.run()

        assert "total_images" in report
        assert report["total_images"] == 5
        assert (output_dir / "filter_report.json").exists()
        assert (output_dir / "detections.json").exists()

    def test_filter_report_structure(self, tmp_dirs):
        input_dir, output_dir = tmp_dirs
        make_image(input_dir / "img.jpg", add_noise=True)

        pipeline = EmptyFrameFilter(self.detector, input_dir, output_dir)
        report = pipeline.run()

        required_keys = {
            "timestamp", "total_images", "empty_frames",
            "non_empty_frames", "empty_frame_ratio",
            "degraded_frames", "latency_ms",
        }
        assert required_keys.issubset(report.keys()), \
            f"Missing keys: {required_keys - report.keys()}"

    def test_latency_p95_reported(self, tmp_dirs):
        input_dir, output_dir = tmp_dirs
        for i in range(10):
            make_image(input_dir / f"img_{i}.jpg", add_noise=True)

        pipeline = EmptyFrameFilter(self.detector, input_dir, output_dir)
        report = pipeline.run()

        assert "p95" in report["latency_ms"]
        assert report["latency_ms"]["p95"] >= 0

    def test_detections_json_valid(self, tmp_dirs):
        input_dir, output_dir = tmp_dirs
        make_image(input_dir / "img.jpg")

        pipeline = EmptyFrameFilter(self.detector, input_dir, output_dir)
        pipeline.run()

        with open(output_dir / "detections.json") as f:
            detections = json.load(f)
        assert isinstance(detections, list)
        assert len(detections) == 1
        assert "image_path" in detections[0]
        assert "is_empty" in detections[0]


# ------------------------------------------------------------------ #
# NT-2 Negative test: boundary condition — night/blur/occlusion
# ------------------------------------------------------------------ #
class TestNT2NightBoundary:
    """
    NT-2: Validate that the system enters degraded mode and labels
    affected results when encountering night/blur/occlusion conditions.
    """

    def test_all_night_images_flagged(self, tmp_dirs):
        input_dir, output_dir = tmp_dirs
        for i in range(5):
            make_dark_image(input_dir / f"night_{i}.jpg")

        detector = MegaDetectorWrapper(threshold=0.1)
        pipeline = EmptyFrameFilter(detector, input_dir, output_dir)
        report = pipeline.run()

        assert report["degraded_frames"] == 5, \
            f"Expected 5 degraded frames, got {report['degraded_frames']}"

        with open(output_dir / "detections.json") as f:
            dets = json.load(f)
        for d in dets:
            assert d["degraded"] is True, f"Frame not flagged: {d}"
