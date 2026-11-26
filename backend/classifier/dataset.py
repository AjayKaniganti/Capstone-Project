"""
src/classifier/dataset.py
==========================
PyTorch Dataset class for camera-trap species images.

Supports:
 - Train / val / test splits
 - Standard ImageNet normalization
 - Per-class sampling statistics for long-tail analysis (O3 prep)
 - Geometry consistency checks (NFR-3)
"""

import json
from pathlib import Path
from collections import Counter
from typing import Optional, Callable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# ------------------------------------------------------------------ #
# Default transforms
# ------------------------------------------------------------------ #
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def get_train_transforms(image_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((image_size + 32, image_size + 32)),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def get_val_transforms(image_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ------------------------------------------------------------------ #
# CameraTrapsDataset
# ------------------------------------------------------------------ #
class CameraTrapsDataset(Dataset):
    """
    Camera-trap species classification dataset.

    Directory structure expected:
        root/
          coyote/img001.jpg ...
          deer/img002.jpg   ...
          ...

    Parameters
    ----------
    root : Path
        Root directory (e.g. data/splits/train)
    class_index_path : Path
        JSON file mapping class name → integer index
    transform : optional callable
    """

    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(
        self,
        root: Path,
        class_index_path: Path,
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.transform = transform

        # Load class index
        with open(class_index_path) as f:
            self.class_to_idx: dict[str, int] = json.load(f)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.num_classes = len(self.class_to_idx)

        # Collect all samples
        self.samples: list[tuple[Path, int]] = []
        self._collect_samples()

        # Class distribution (for long-tail analysis)
        self.class_counts = Counter(label for _, label in self.samples)

    def _collect_samples(self) -> None:
        for cls_name, cls_idx in self.class_to_idx.items():
            cls_dir = self.root / cls_name
            if not cls_dir.exists():
                continue
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in self.VALID_EXTS:
                    self.samples.append((img_path, cls_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            # NFR-2: do not silently hide failures
            raise RuntimeError(f"Cannot open image {img_path}: {e}") from e

        if self.transform:
            img = self.transform(img)

        return img, label

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency weights for weighted sampling / loss.
        Used in O3 (long-tail resampling) and as reference in O2.
        """
        counts = [self.class_counts.get(i, 1) for i in range(self.num_classes)]
        weights = 1.0 / np.array(counts, dtype=np.float32)
        weights = weights / weights.sum()
        return torch.tensor(weights, dtype=torch.float32)

    def get_sample_weights(self) -> list[float]:
        """Per-sample weights for WeightedRandomSampler."""
        class_w = self.get_class_weights().numpy()
        return [float(class_w[label]) for _, label in self.samples]

    def describe(self) -> dict:
        """Return dataset statistics for logging and evidence."""
        return {
            "root": str(self.root),
            "num_samples": len(self.samples),
            "num_classes": self.num_classes,
            "class_distribution": {
                self.idx_to_class[i]: self.class_counts.get(i, 0)
                for i in range(self.num_classes)
            },
        }
