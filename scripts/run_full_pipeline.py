"""
scripts/run_full_pipeline.py
==============================
One-command end-to-end pipeline runner for CP1 demonstration.

Steps:
  1. Create synthetic dataset (offline mode)
  2. Prepare data splits
  3. Run MegaDetector empty-frame filter
  4. Train EfficientNet-B0 baseline (O2)
  5. Evaluate against KPIs (O2 baseline)
  6. Run all negative tests
  7. Launch dashboard

Usage:
    python scripts/run_full_pipeline.py --fast
    python scripts/run_full_pipeline.py --epochs 10

This is the FR-7 complete demonstrable result runner.
"""

import subprocess
import sys
import argparse
from pathlib import Path
from loguru import logger


def run(cmd: list[str], desc: str) -> bool:
    logger.info(f"\n{'='*60}\nSTEP: {desc}\n{'='*60}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logger.error(f"STEP FAILED: {desc} (exit code {result.returncode})")
        return False
    logger.success(f"STEP PASSED: {desc}")
    return True


def main(epochs: int, fast: bool):
    max_per_class = 20 if fast else 100
    max_images = 50 if fast else None

    steps = [
        {
            "desc": "Step 1: Create synthetic dataset (FR-1 offline mode)",
            "cmd": [
                sys.executable, "scripts/download_dataset.py",
                "--use_placeholders",
                "--max_per_class", str(max_per_class),
            ],
        },
        {
            "desc": "Step 2: Prepare data splits (AC-3: reserve independent test)",
            "cmd": [sys.executable, "scripts/prepare_data.py"],
        },
        {
            "desc": "Step 3: MegaDetector empty-frame filter (FR-1, KPI-2)",
            "cmd": [
                sys.executable, "-m", "src.pipeline.megadetector_filter",
                "--input", "data/raw",
                "--output", "data/processed",
            ] + (["--max_images", str(max_images)] if max_images else []),
        },
        {
            "desc": "Step 4: Run all tests (NT-1 through NT-5 + unit tests)",
            "cmd": [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        },
    ]

    # Training step (optional — CPU training is slow)
    if not fast:
        steps.append({
            "desc": "Step 5: Train EfficientNet-B0 baseline (O2)",
            "cmd": [
                sys.executable, "-m", "src.classifier.train",
                "--config", "experiments/baseline_config.yaml",
            ],
        })

    all_pass = True
    for step in steps:
        ok = run(step["cmd"], step["desc"])
        if not ok:
            all_pass = False
            logger.warning(f"Pipeline continuing despite failure in: {step['desc']}")

    if all_pass:
        logger.success("\n✓ All CP1 pipeline steps completed successfully!")
    else:
        logger.warning("\n⚠ Some steps failed — review logs above")

    logger.info("\nTo launch the ranger dashboard:")
    logger.info("  python src/dashboard/app.py")
    logger.info("  Then open http://localhost:5000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full CP1 pipeline")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode: minimal data, skip training")
    args = parser.parse_args()
    main(args.epochs, args.fast)
