"""
scripts/detect_image.py
=======================
CLI tool to run wildlife species detection on any image file or directory of images.

Usage:
    # Single image
    python scripts/detect_image.py --image path/to/animal.jpg
    python scripts/detect_image.py --image data/raw/coyote/placeholder_0001.jpg --save

    # Directory of images
    python scripts/detect_image.py --dir data/raw/deer --limit 5
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import cv2

from src.pipeline.detector import WildlifeDetector


def main():
    parser = argparse.ArgumentParser(description="Wildlife Camera-Trap Species Detection on Images")
    parser.add_argument("--image", type=str, help="Path to single image file to detect")
    parser.add_argument("--dir", type=str, help="Directory containing images to process")
    parser.add_argument("--save", action="store_true", help="Save annotated output image to data/captures/")
    parser.add_argument("--output_dir", type=str, default="data/captures", help="Output directory for annotated saves")
    parser.add_argument("--limit", type=int, default=10, help="Max images to process in directory mode")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth", help="Model checkpoint")
    args = parser.parse_args()

    print("\n=======================================================")
    print(" WildGuard AI — Camera-Trap Image Species Detector")
    print("=======================================================\n")

    detector = WildlifeDetector(checkpoint_path=args.checkpoint)

    targets = []
    if args.image:
        targets.append(Path(args.image))
    elif args.dir:
        p = Path(args.dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        targets = [f for f in p.glob("*") if f.suffix.lower() in exts][:args.limit]
    else:
        # Default fallback to first test image in data
        sample = Path("data/splits/test")
        sample_imgs = list(sample.rglob("*.jpg"))
        if sample_imgs:
            targets = sample_imgs[:3]
            print(f"No --image supplied. Testing on sample test split images: {[t.name for t in targets]}\n")
        else:
            print("No images found. Please supply --image <path> or run scripts/download_dataset.py first.")
            return

    for idx, img_path in enumerate(targets, 1):
        print(f"[{idx}/{len(targets)}] Processing: {img_path}")
        result = detector.detect(img_path, save_snapshot=args.save, snapshot_dir=args.output_dir)

        print(f"  → Predicted Species : {result['species'].upper()}")
        print(f"  → Confidence        : {result['confidence']}%")
        print(f"  → Empty Frame?      : {result['is_empty']}")
        print(f"  → Degraded?         : {result['degraded']} ({result['degraded_reason'] or 'Normal'})")
        print(f"  → Inference Latency : {result['latency_ms']} ms")
        print("  → Top Candidates    :")
        for cand in result['top_candidates']:
            print(f"      • {cand['species']:<12}: {cand['confidence']}%")

        if args.save:
            species_prefix = f"{img_path.parent.name}_" if img_path.parent.name else ""
            out_file = Path(args.output_dir) / f"annotated_{species_prefix}{img_path.stem}.jpg"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_file), result["annotated_frame"])
            print(f"  → Annotated saved to: {out_file}")

        print("-" * 55)

    print("\nDone! All detections logged to centralized database at data/wildlife_detections.db\n")


if __name__ == "__main__":
    main()
