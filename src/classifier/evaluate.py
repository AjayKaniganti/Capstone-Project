"""
src/classifier/evaluate.py
===========================
Comprehensive evaluation of the trained classifier.

Measures ALL KPIs required by the capstone charter:
  KPI-1  Recall on rare species
  KPI-2  Empty-frame filter accuracy (loaded from filter_report.json)
  KPI-3  Time saved (p95 latency proxy vs manual review baseline)
  KPI-4  Critical-scene failure rate
  KPI-5  Cross-condition performance gap
  KPI-6  Inference latency p95 (ms)

Implements AC-1 (representative), AC-3 (independent partition),
AC-4 (frozen resource envelope).

Outputs:
  evidence/baseline/kpi_results.json
  evidence/baseline/confusion_matrix.json
  evidence/baseline/per_class_report.json

Usage:
    python src/classifier/evaluate.py --checkpoint models/best_model.pth
    python src/classifier/evaluate.py --checkpoint models/best_model.pth --split independent_test
"""

import json
import time
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, recall_score, average_precision_score
)
from scipy import stats
import yaml
from loguru import logger
from tqdm import tqdm

from .dataset import CameraTrapsDataset, get_val_transforms
from .model import SpeciesClassifier


MANUAL_REVIEW_BASELINE_MS_PER_IMAGE = 15_000.0  # 15 seconds per image (conservative)


def bootstrap_ci(metric_fn, y_true, y_pred, n=1000, ci=0.95) -> tuple[float, float]:
    """95% bootstrap confidence interval for a scalar metric."""
    n_samples = len(y_true)
    boot_scores = []
    rng = np.random.default_rng(42)
    for _ in range(n):
        idx = rng.integers(0, n_samples, size=n_samples)
        try:
            score = metric_fn(y_true[idx], y_pred[idx])
            boot_scores.append(score)
        except Exception:
            pass
    boot_scores = np.array(boot_scores)
    alpha = (1 - ci) / 2
    return float(np.quantile(boot_scores, alpha)), float(np.quantile(boot_scores, 1 - alpha))


class Evaluator:

    def __init__(self, checkpoint_path: str, cfg: dict, split: str = "independent_test"):
        self.cfg = cfg
        self.split = split
        self.report_dir = Path(cfg["evaluation"]["report_dir"])
        self.report_dir.mkdir(parents=True, exist_ok=True)

        splits_dir = Path(cfg["data"]["splits_dir"])
        class_index_path = splits_dir / "class_index.json"

        self.dataset = CameraTrapsDataset(
            splits_dir / split,
            class_index_path,
            transform=get_val_transforms(cfg["data"]["image_size"]),
        )
        self.loader = DataLoader(
            self.dataset, batch_size=cfg["training"]["batch_size"],
            shuffle=False, num_workers=0,
        )

        with open(class_index_path) as f:
            self.class_to_idx: dict[str, int] = json.load(f)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.num_classes = len(self.class_to_idx)

        # Load model
        self.device = torch.device("cpu")
        self.model = SpeciesClassifier.load_checkpoint(
            checkpoint_path, num_classes=self.num_classes
        ).to(self.device)
        self.model.eval()
        logger.info(f"Evaluating on split='{split}' | {len(self.dataset)} images")

    def run_inference(self) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Run inference, return (true_labels, pred_labels, latencies_ms)."""
        all_true, all_pred, latencies = [], [], []

        with torch.no_grad():
            for imgs, labels in tqdm(self.loader, desc="Inference"):
                t0 = time.perf_counter()
                outputs = self.model(imgs.to(self.device))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0 / imgs.size(0)

                preds = outputs.argmax(dim=1)
                all_true.extend(labels.numpy().tolist())
                all_pred.extend(preds.cpu().numpy().tolist())
                latencies.extend([elapsed_ms] * imgs.size(0))

        return np.array(all_true), np.array(all_pred), latencies

    def identify_rare_classes(self, top_n_rare: int = 3) -> list[int]:
        """Return indices of the rarest classes (least samples)."""
        counts = self.dataset.class_counts
        sorted_classes = sorted(counts.items(), key=lambda x: x[1])
        rare_indices = [idx for idx, _ in sorted_classes[:top_n_rare]]
        rare_names = [self.idx_to_class[i] for i in rare_indices]
        logger.info(f"Rare classes (bottom {top_n_rare}): {rare_names}")
        return rare_indices

    def compute_kpis(self, y_true: np.ndarray, y_pred: np.ndarray,
                     latencies: list[float]) -> dict:
        kpis = {}
        rare_indices = self.identify_rare_classes()

        # ---- KPI-1: Recall on rare species ----
        rare_mask = np.isin(y_true, rare_indices)
        if rare_mask.sum() > 0:
            rare_recall = recall_score(
                y_true[rare_mask], y_pred[rare_mask],
                average="macro", zero_division=0
            )
            rare_ci = bootstrap_ci(
                lambda yt, yp: recall_score(yt, yp, average="macro", zero_division=0),
                y_true[rare_mask], y_pred[rare_mask]
            )
        else:
            rare_recall, rare_ci = 0.0, (0.0, 0.0)

        kpis["KPI-1_rare_species_recall"] = {
            "value": round(rare_recall * 100, 2),
            "unit": "%",
            "95ci": [round(x * 100, 2) for x in rare_ci],
            "rare_class_indices": rare_indices,
            "rare_class_names": [self.idx_to_class[i] for i in rare_indices],
        }

        # ---- KPI-2: Empty-frame filter accuracy ----
        filter_report_path = Path("data/processed/filter_report.json")
        if filter_report_path.exists():
            with open(filter_report_path) as f:
                fr = json.load(f)
            kpis["KPI-2_empty_frame_filter_accuracy"] = {
                "value": "See filter_report.json",
                "empty_frame_ratio": fr.get("empty_frame_ratio"),
                "note": "Ground-truth labels needed for precise accuracy; use NT-1 test fixture",
            }
        else:
            kpis["KPI-2_empty_frame_filter_accuracy"] = {
                "value": "N/A — run megadetector_filter.py first",
            }

        # ---- KPI-3: Time saved (p95 latency vs manual baseline) ----
        lats = sorted(latencies)
        p50 = np.percentile(lats, 50)
        p95 = np.percentile(lats, 95)
        p99 = np.percentile(lats, 99)
        time_saved_pct = max(0, (MANUAL_REVIEW_BASELINE_MS_PER_IMAGE - p95) /
                             MANUAL_REVIEW_BASELINE_MS_PER_IMAGE * 100)
        kpis["KPI-3_time_saved"] = {
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "latency_p99_ms": round(p99, 2),
            "manual_baseline_ms": MANUAL_REVIEW_BASELINE_MS_PER_IMAGE,
            "time_saved_pct": round(time_saved_pct, 1),
            "unit": "ms / image",
            "trials": len(lats),
        }

        # ---- KPI-4: Critical-scene failure rate ----
        # Critical = misclassified rare species (most consequential for conservation)
        critical_misses = int(np.sum((y_true != y_pred) & rare_mask))
        total_rare = int(rare_mask.sum())
        crit_fail_rate = critical_misses / total_rare if total_rare > 0 else 0.0
        kpis["KPI-4_critical_scene_failure_rate"] = {
            "value": round(crit_fail_rate * 100, 2),
            "unit": "%",
            "critical_misses": critical_misses,
            "total_rare_samples": total_rare,
        }

        # ---- KPI-5: Cross-condition performance gap ----
        per_class_recalls = recall_score(
            y_true, y_pred, average=None, zero_division=0
        )
        max_r = float(per_class_recalls.max()) if len(per_class_recalls) else 0
        min_r = float(per_class_recalls.min()) if len(per_class_recalls) else 0
        kpis["KPI-5_cross_condition_performance_gap"] = {
            "value": round((max_r - min_r) * 100, 2),
            "unit": "%",
            "max_class_recall": round(max_r * 100, 2),
            "min_class_recall": round(min_r * 100, 2),
        }

        # ---- KPI-6: Inference latency p95 ----
        kpis["KPI-6_inference_latency_p95_ms"] = {
            "value": round(p95, 2),
            "unit": "ms",
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "p99": round(p99, 2),
            "trials": len(lats),
        }

        return kpis

    def run(self) -> dict:
        y_true, y_pred, latencies = self.run_inference()

        # Overall metrics
        overall_acc = float(np.mean(y_true == y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_true, y_pred).tolist()
        cr = classification_report(
            y_true, y_pred,
            target_names=[self.idx_to_class[i] for i in range(self.num_classes)],
            output_dict=True, zero_division=0
        )

        kpis = self.compute_kpis(y_true, y_pred, latencies)

        result = {
            "experiment": self.cfg["experiment"]["name"],
            "split": self.split,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "overall_accuracy": round(overall_acc * 100, 2),
            "macro_f1": round(macro_f1, 4),
            "num_samples": len(y_true),
            "kpis": kpis,
            "per_class_report": cr,
        }

        # Save results
        with open(self.report_dir / "kpi_results.json", "w") as f:
            json.dump(result, f, indent=2)
        with open(self.report_dir / "confusion_matrix.json", "w") as f:
            json.dump({
                "matrix": cm,
                "classes": [self.idx_to_class[i] for i in range(self.num_classes)]
            }, f, indent=2)
        with open(self.report_dir / "per_class_report.json", "w") as f:
            json.dump(cr, f, indent=2)

        logger.success(f"Evaluation complete → {self.report_dir}")
        logger.info(f"Overall accuracy: {overall_acc * 100:.2f}%  Macro-F1: {macro_f1:.4f}")

        # Print KPI summary
        print("\n=== KPI Summary (O2 Baseline) ===")
        for kpi_name, kpi_data in kpis.items():
            val = kpi_data.get("value", "N/A")
            unit = kpi_data.get("unit", "")
            ci = kpi_data.get("95ci", None)
            ci_str = f" [95% CI: {ci[0]}–{ci[1]}]" if ci else ""
            print(f"  {kpi_name}: {val} {unit}{ci_str}")

        return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate species classifier (O2 KPIs)")
    parser.add_argument("--checkpoint", type=str,
                        default="models/best_model.pth")
    parser.add_argument("--config", type=Path,
                        default=Path("experiments/baseline_config.yaml"))
    parser.add_argument("--split", type=str, default="independent_test",
                        choices=["train", "val", "test", "independent_test"])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    evaluator = Evaluator(args.checkpoint, cfg, split=args.split)
    evaluator.run()


if __name__ == "__main__":
    main()
