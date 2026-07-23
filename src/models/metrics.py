"""
Regression Evaluation Metrics Module for Sales Prediction System.
Computes comprehensive evaluation metrics including R2, Adjusted R2, MAE, MSE, RMSE, MAPE,
Median Absolute Error, and Explained Variance Score.
"""

import numpy as np
from typing import Dict, Any
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    explained_variance_score
)

def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_features: int = 1
) -> Dict[str, float]:
    """
    Computes all standard regression evaluation metrics.
    
    Args:
        y_true: Ground truth target array.
        y_pred: Model predictions array.
        num_features: Number of features used in the model (for Adjusted R2).
        
    Returns:
        Dict[str, float]: Dictionary of metric values.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)

    # 1. R2 Score
    r2 = float(r2_score(y_true, y_pred))

    # 2. Adjusted R2 Score
    if n > num_features + 1:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - num_features - 1))
    else:
        adj_r2 = r2

    # 3. Mean Absolute Error (MAE)
    mae = float(mean_absolute_error(y_true, y_pred))

    # 4. Mean Squared Error (MSE) & RMSE
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))

    # 5. Mean Absolute Percentage Error (MAPE)
    try:
        mape = float(mean_absolute_percentage_error(y_true, y_pred))
    except Exception:
        mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(1e-5, np.abs(y_true)))))

    # 6. Median Absolute Error (MedAE)
    medae = float(median_absolute_error(y_true, y_pred))

    # 7. Explained Variance Score (EVS)
    evs = float(explained_variance_score(y_true, y_pred))

    return {
        "r2": round(r2, 4),
        "adjusted_r2": round(adj_r2, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "median_absolute_error": round(medae, 4),
        "explained_variance": round(evs, 4)
    }
