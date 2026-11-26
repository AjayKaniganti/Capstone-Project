"""
src/utils/metrics.py
=====================
Reusable metric functions shared across evaluate.py and negative tests.

Implements NFR-4: Small, rare and safety-critical objects reported
separately from aggregate accuracy.
"""

from typing import Optional
import numpy as np
from sklearn.metrics import (
    recall_score, precision_score, f1_score,
    confusion_matrix, average_precision_score
)


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int) -> np.ndarray:
    """Return per-class recall array of shape (num_classes,)."""
    return recall_score(y_true, y_pred, labels=list(range(num_classes)),
                        average=None, zero_division=0)


def rare_class_recall(y_true: np.ndarray, y_pred: np.ndarray,
                      rare_indices: list[int]) -> float:
    """Macro recall restricted to rare classes (KPI-1)."""
    mask = np.isin(y_true, rare_indices)
    if mask.sum() == 0:
        return 0.0
    return float(recall_score(y_true[mask], y_pred[mask],
                              average="macro", zero_division=0))


def critical_failure_rate(y_true: np.ndarray, y_pred: np.ndarray,
                          critical_indices: list[int]) -> float:
    """Fraction of critical-class samples that are misclassified (KPI-4)."""
    mask = np.isin(y_true, critical_indices)
    if mask.sum() == 0:
        return 0.0
    misclassified = int(np.sum((y_true != y_pred) & mask))
    return misclassified / int(mask.sum())


def cross_condition_gap(per_class_recalls: np.ndarray) -> float:
    """Difference between best and worst per-class recall (KPI-5)."""
    return float(per_class_recalls.max() - per_class_recalls.min())


def latency_percentiles(latencies_ms: list[float]) -> dict:
    """Return p50, p95, p99 latency statistics (KPI-6)."""
    arr = np.array(latencies_ms, dtype=float)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "n": len(latencies_ms),
    }


def bootstrap_confidence_interval(metric_fn, y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   n_boot: int = 1000,
                                   ci: float = 0.95) -> tuple[float, float]:
    """Parametric bootstrap CI for a scalar metric."""
    rng = np.random.default_rng(42)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            pass
    alpha = (1 - ci) / 2
    scores = np.array(scores)
    return float(np.quantile(scores, alpha)), float(np.quantile(scores, 1 - alpha))
