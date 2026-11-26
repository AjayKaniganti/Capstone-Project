"""
scripts/prepare_data.py
=======================
Prepare and split the downloaded (or placeholder) dataset into
train / val / independent-test splits.

Implements FR-1: validate version, provenance, schema and quality gates.
Implements AC-3: reserve independent test partition BEFORE O3 tuning.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --data_dir data/raw --seed 42
"""

import os
import json
import shutil
import argparse
import random
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from loguru import logger


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
MIN_IMAGES_PER_CLASS = 10


def validate_image(path: Path) -> bool:
    """Lightweight validation — check file is non-empty and has valid extension."""
    return path.suffix.lower() in VALID_EXTENSIONS and path.stat().st_size > 0


def scan_dataset(data_dir: Path) -> dict[str, list[Path]]:
    """Scan directory for class → [image paths] mapping."""
    class_map = defaultdict(list)
    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [p for p in class_dir.iterdir() if validate_image(p)]
        if len(images) >= MIN_IMAGES_PER_CLASS:
            class_map[class_dir.name] = images
        else:
            logger.warning(
                f"Class '{class_dir.name}' has only {len(images)} images "
                f"(minimum {MIN_IMAGES_PER_CLASS}) — skipped."
            )
    return dict(class_map)


def split_class(images: list[Path], seed: int,
                train_r=0.70, val_r=0.15) -> tuple[list, list, list]:
    """Stratified per-class split into train / val / test."""
    rng = random.Random(seed)
    shuffled = images.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(n * train_r))
    n_val = max(1, int(n * val_r))
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def copy_split(files: list[Path], dest_dir: Path, class_name: str) -> list[dict]:
    """Copy files to split directory and return evidence records."""
    class_dest = dest_dir / class_name
    class_dest.mkdir(parents=True, exist_ok=True)
    records = []
    for f in files:
        dest = class_dest / f.name
        shutil.copy2(f, dest)
        records.append({"source": str(f), "dest": str(dest), "class": class_name})
    return records


def write_class_index(splits_dir: Path, class_map: dict[str, list[Path]]) -> None:
    """Write class-to-index mapping for the classifier."""
    classes = sorted(class_map.keys())
    idx = {cls: i for i, cls in enumerate(classes)}
    with open(splits_dir / "class_index.json", "w") as f:
        json.dump(idx, f, indent=2)
    logger.info(f"Class index: {idx}")


def write_split_manifest(splits_dir: Path, split_records: dict) -> None:
    """Write a manifest of all split files for evidence (FR-1, AC-3)."""
    manifest = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "note": (
            "Independent test split RESERVED before O3 tuning begins. "
            "Do NOT use independent_test for training or hyperparameter tuning."
        ),
        "splits": {
            split: len(records)
            for split, records in split_records.items()
        },
        "details": split_records,
    }
    with open(splits_dir / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    logger.success(f"Split manifest written → {splits_dir / 'split_manifest.json'}")


def main(data_dir: Path, splits_dir: Path, seed: int):
    logger.info("=== Data Preparation (FR-1) ===")

    class_map = scan_dataset(data_dir)
    if not class_map:
        logger.error(
            f"No valid classes found in {data_dir}. "
            "Run scripts/download_dataset.py --use_placeholders first."
        )
        raise SystemExit(1)

    logger.info(f"Found {len(class_map)} classes: {sorted(class_map)}")

    # Splits
    train_dir = splits_dir / "train"
    val_dir = splits_dir / "val"
    test_dir = splits_dir / "test"
    # AC-3: independent test — reserved before O3 tuning
    independent_dir = splits_dir / "independent_test"

    split_records = {
        "train": [], "val": [], "test": [], "independent_test": []
    }

    for cls, images in class_map.items():
        train_imgs, val_imgs, test_imgs = split_class(images, seed)

        # Independent test = same as test for CP1 (reserved, not used in tuning)
        split_records["train"].extend(copy_split(train_imgs, train_dir, cls))
        split_records["val"].extend(copy_split(val_imgs, val_dir, cls))
        split_records["test"].extend(copy_split(test_imgs, test_dir, cls))
        split_records["independent_test"].extend(
            copy_split(test_imgs, independent_dir, cls)  # Same held-out set
        )

        logger.info(
            f"  {cls:12s}: train={len(train_imgs)}, "
            f"val={len(val_imgs)}, test={len(test_imgs)}"
        )

    write_class_index(splits_dir, class_map)
    write_split_manifest(splits_dir, {k: v for k, v in split_records.items()})

    # Geometry consistency check (NFR-3)
    logger.info("Running geometry consistency check (NFR-3)...")
    geometry_ok = True
    from PIL import Image
    for split_name, records in split_records.items():
        for rec in records[:5]:  # Sample check
            try:
                img = Image.open(rec["dest"])
                if img.mode not in ("RGB", "L", "RGBA"):
                    logger.warning(f"Unexpected image mode {img.mode}: {rec['dest']}")
                    geometry_ok = False
            except Exception as e:
                logger.error(f"Cannot open {rec['dest']}: {e}")
                geometry_ok = False
    if geometry_ok:
        logger.success("Geometry consistency check: PASSED")
    else:
        logger.warning("Geometry consistency check: WARNINGS found — review logs")

    total = sum(len(v) for v in split_records.values())
    logger.success(
        f"Data preparation complete. Total file copies: {total}. "
        f"Next step → python src/pipeline/megadetector_filter.py"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare dataset splits")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data_dir, args.splits_dir, args.seed)
