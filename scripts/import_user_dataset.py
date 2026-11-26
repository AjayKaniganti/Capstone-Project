"""
scripts/import_user_dataset.py
==============================
Imports and extracts images from user's custom wildlife dataset
(D:\\PythonProject object detection\\final_data) into data/raw/
for Buffalo, Elephant, Rhino, and Zebra.
"""

import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USER_DATASET = Path(r"D:\PythonProject object detection\final_data")
DEST_DIR = PROJECT_ROOT / "data" / "raw"

NAMES = {0: "buffalo", 1: "elephant", 2: "rhino", 3: "zebra"}


def main():
    print("=" * 60)
    print(" Ingesting Wildlife Dataset into WildGuard AI")
    print(f" Source: {USER_DATASET}")
    print("=" * 60)

    if not USER_DATASET.exists():
        print(f"Error: {USER_DATASET} not found.")
        return

    for cid, sp_name in NAMES.items():
        (DEST_DIR / sp_name).mkdir(parents=True, exist_ok=True)

    counts = {k: 0 for k in NAMES.values()}
    max_per_class = 80  # ample representative samples for fine-tuning

    for split in ["train", "valid", "test"]:
        img_dir = USER_DATASET / split / "images"
        lbl_dir = USER_DATASET / split / "labels"

        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            img_file = img_dir / f"{lbl_file.stem}.jpg"
            if not img_file.exists():
                img_file = img_dir / f"{lbl_file.stem}.png"
            if not img_file.exists():
                continue

            content = lbl_file.read_text().strip()
            if not content:
                continue

            lines = content.split("\n")
            try:
                with Image.open(img_file) as img:
                    img = img.convert("RGB")
                    iw, ih = img.size

                    for b_idx, line in enumerate(lines):
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cid = int(parts[0])
                        if cid not in NAMES:
                            continue

                        sp_name = NAMES[cid]
                        if counts[sp_name] >= max_per_class:
                            continue

                        xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                        x1 = max(0, int((xc - bw / 2) * iw))
                        y1 = max(0, int((yc - bh / 2) * ih))
                        x2 = min(iw, int((xc + bw / 2) * iw))
                        y2 = min(ih, int((yc + bh / 2) * ih))

                        if (x2 - x1) > 30 and (y2 - y1) > 30:
                            crop = img.crop((x1, y1, x2, y2)).resize((224, 224))
                            save_name = f"user_{split}_{lbl_file.stem}_box{b_idx}.jpg"
                            crop.save(DEST_DIR / sp_name / save_name, quality=92)
                            counts[sp_name] += 1

            except Exception as e:
                pass

        print(f"Processed split '{split}' — Current counts: {counts}")

    print("\n✓ Ingestion complete! Summary:")
    for sp_name, c in counts.items():
        print(f"  • {sp_name.upper():<12}: {c} high-resolution real samples in data/raw/{sp_name}/")


if __name__ == "__main__":
    main()
