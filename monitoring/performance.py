"""
Model Accuracy & Degradation Performance Tracker.
"""

from typing import Dict, Any
import numpy as np
from src.models.metrics import compute_regression_metrics

class PerformanceTracker:
    """Tracks accuracy degradation on production ground truth labels."""
    @staticmethod
    def evaluate_production_batch(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        return compute_regression_metrics(y_true, y_pred)
