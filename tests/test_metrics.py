"""Unit tests for regression metrics module."""

import numpy as np
import pytest
from src.models.metrics import compute_regression_metrics

def test_compute_regression_metrics_perfect():
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    metrics = compute_regression_metrics(y_true, y_pred, num_features=2)

    assert metrics["r2"] == 1.0
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["mape"] == 0.0

def test_compute_regression_metrics_imperfect():
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([12.0, 18.0, 31.0, 39.0, 52.0])
    metrics = compute_regression_metrics(y_true, y_pred, num_features=1)

    assert "r2" in metrics
    assert "adjusted_r2" in metrics
    assert "rmse" in metrics
    assert "mae" in metrics
    assert metrics["r2"] > 0.90
