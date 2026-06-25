"""evaluation 残差分析 + 对比工具测试"""

import numpy as np
import pytest
from src.evaluation.residuals import select_threshold, compute_metrics, score_anomaly
from src.evaluation.comparison import compare_detectors


def test_select_threshold_percentile():
    residuals = np.random.exponential(scale=1.0, size=1000)
    th = select_threshold(residuals, alpha=0.95, method="percentile")
    assert np.quantile(residuals, 0.95) - 0.1 < th < np.quantile(residuals, 0.95) + 0.1


def test_compute_metrics():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.0]])
    m = compute_metrics(y_true, y_pred)
    assert "mae" in m and "rmse" in m and "r2" in m
    assert m["mae"].shape == (2,)
    assert m["r2"][1] >= 0.99


def test_score_anomaly():
    residuals = np.array([0.1, 0.2, 0.1, 3.0, 0.15, 4.0])
    labels, scores = score_anomaly(residuals, threshold=0.5)
    assert labels.tolist() == [0, 0, 0, 1, 0, 1]
    assert np.array_equal(scores, residuals)


def test_compare_detectors():
    results = {
        "pca": {"mae": 2.0, "rmse": 3.0, "r2": 0.90},
        "mlp": {"mae": 1.5, "rmse": 2.0, "r2": 0.95},
    }
    df = compare_detectors(results)
    assert df.shape == (2, 6)
    assert df.loc["mlp", "rank_r2"] == 1
