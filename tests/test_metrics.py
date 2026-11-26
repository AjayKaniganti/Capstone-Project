"""
tests/test_metrics.py
======================
Tests for shared metric utilities.
"""

import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.metrics import (
    per_class_recall, rare_class_recall, critical_failure_rate,
    cross_condition_gap, latency_percentiles, bootstrap_confidence_interval
)


class TestMetrics:

    def test_per_class_recall_shape(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 0, 2])
        recalls = per_class_recall(y_true, y_pred, num_classes=3)
        assert len(recalls) == 3

    def test_rare_class_recall_zero_when_all_missed(self):
        y_true = np.array([0, 0, 0, 1, 2])
        y_pred = np.array([0, 0, 0, 0, 0])
        r = rare_class_recall(y_true, y_pred, rare_indices=[1, 2])
        assert r == pytest.approx(0.0)

    def test_rare_class_recall_one_when_all_correct(self):
        y_true = np.array([1, 2, 1, 2])
        y_pred = np.array([1, 2, 1, 2])
        r = rare_class_recall(y_true, y_pred, rare_indices=[1, 2])
        assert r == pytest.approx(1.0)

    def test_critical_failure_rate_zero(self):
        y_true = np.array([1, 1, 2])
        y_pred = np.array([1, 1, 2])
        rate = critical_failure_rate(y_true, y_pred, critical_indices=[1, 2])
        assert rate == pytest.approx(0.0)

    def test_critical_failure_rate_all_fail(self):
        y_true = np.array([1, 2])
        y_pred = np.array([0, 0])
        rate = critical_failure_rate(y_true, y_pred, critical_indices=[1, 2])
        assert rate == pytest.approx(1.0)

    def test_cross_condition_gap(self):
        recalls = np.array([1.0, 0.5, 0.2])
        gap = cross_condition_gap(recalls)
        assert gap == pytest.approx(0.8)

    def test_latency_percentiles(self):
        lats = list(range(100, 200))  # 100 values: 100ms to 199ms
        p = latency_percentiles(lats)
        assert p["p50"] <= p["p95"] <= p["p99"]
        assert p["n"] == 100
        assert p["min"] == 100

    def test_bootstrap_ci_bounds(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1] * 5)
        y_pred = y_true.copy()
        from sklearn.metrics import recall_score
        lo, hi = bootstrap_confidence_interval(
            lambda yt, yp: recall_score(yt, yp, average="macro", zero_division=0),
            y_true, y_pred, n_boot=100
        )
        assert lo <= hi
        assert 0.0 <= lo <= 1.0
        assert 0.0 <= hi <= 1.0
