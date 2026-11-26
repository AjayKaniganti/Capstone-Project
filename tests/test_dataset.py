"""
tests/test_dataset.py
======================
Tests for CameraTrapsDataset loader.

Covers:
  - Dataset scanning and loading
  - Train / val transforms
  - Class weight computation
  - Geometry validity (NFR-3)
  - Empty directory handling

Run:
    pytest tests/test_dataset.py -v
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classifier.dataset import (
    CameraTrapsDataset, get_train_transforms, get_val_transforms
)


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #
@pytest.fixture
def tiny_dataset(tmp_path):
    """Create a minimal dataset with 3 classes × 5 images."""
    classes = ["coyote", "deer", "bobcat"]
    class_index = {cls: i for i, cls in enumerate(classes)}

    # Write class_index.json
    ci_path = tmp_path / "class_index.json"
    with open(ci_path, "w") as f:
        json.dump(class_index, f)

    # Create images
    for cls in classes:
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(5):
            arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{i}.jpg")

    return tmp_path, ci_path, classes


# ------------------------------------------------------------------ #
# Tests
# ------------------------------------------------------------------ #
class TestCameraTrapsDataset:

    def test_dataset_loads(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path, transform=get_val_transforms())
        assert len(ds) == 15  # 3 classes × 5 images

    def test_class_count(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path, transform=get_val_transforms())
        assert ds.num_classes == 3

    def test_getitem_returns_tensor_and_label(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path, transform=get_val_transforms())
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 224, 224)
        assert isinstance(label, int)
        assert 0 <= label < 3

    def test_class_weights_sum_to_one(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path)
        weights = ds.get_class_weights()
        assert abs(weights.sum().item() - 1.0) < 1e-5

    def test_sample_weights_length(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path)
        sw = ds.get_sample_weights()
        assert len(sw) == len(ds)

    def test_describe_returns_dict(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path)
        desc = ds.describe()
        assert "num_samples" in desc
        assert "num_classes" in desc
        assert "class_distribution" in desc

    def test_empty_class_dir_skipped(self, tmp_path):
        """NFR-3: Empty class directory should be skipped cleanly."""
        ci_path = tmp_path / "class_index.json"
        with open(ci_path, "w") as f:
            json.dump({"empty_class": 0}, f)
        (tmp_path / "empty_class").mkdir()
        ds = CameraTrapsDataset(tmp_path, ci_path, transform=get_val_transforms())
        assert len(ds) == 0  # No images loaded

    def test_train_transforms_shape(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path, transform=get_train_transforms(224))
        img, _ = ds[0]
        assert img.shape == (3, 224, 224)

    def test_all_labels_in_range(self, tiny_dataset):
        root, ci_path, classes = tiny_dataset
        ds = CameraTrapsDataset(root, ci_path, transform=get_val_transforms())
        for i in range(len(ds)):
            _, label = ds[i]
            assert 0 <= label < ds.num_classes


# ------------------------------------------------------------------ #
# Tests for transforms
# ------------------------------------------------------------------ #
class TestTransforms:

    def test_val_transform_deterministic(self, tiny_dataset):
        """Val transforms should be deterministic (no random augmentation)."""
        root, ci_path, _ = tiny_dataset
        ds1 = CameraTrapsDataset(root, ci_path, transform=get_val_transforms())
        ds2 = CameraTrapsDataset(root, ci_path, transform=get_val_transforms())
        img1, _ = ds1[0]
        img2, _ = ds2[0]
        assert torch.allclose(img1, img2), "Val transforms should be deterministic"
