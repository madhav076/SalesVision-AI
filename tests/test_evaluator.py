"""Unit tests for ModelEvaluator."""

import os
import numpy as np
import pandas as pd
import pytest
from src.models.evaluator import ModelEvaluator

def test_model_evaluator_generate_comparison(tmp_path):
    evaluator = ModelEvaluator(
        reports_dir=os.path.join(tmp_path, "reports"),
        figures_dir=os.path.join(tmp_path, "figures")
    )

    results_list = [
        {
            "model_name": "Ridge Regression",
            "cross_validation_score": 0.85,
            "training_time_sec": 0.1,
            "prediction_time_sec": 0.01,
            "best_parameters": "{'alpha': 1.0}",
            "r2": 0.86, "adjusted_r2": 0.85, "rmse": 15.0, "mae": 10.0, "mape": 0.05
        },
        {
            "model_name": "Random Forest",
            "cross_validation_score": 0.92,
            "training_time_sec": 0.5,
            "prediction_time_sec": 0.02,
            "best_parameters": "{'n_estimators': 50}",
            "r2": 0.93, "adjusted_r2": 0.92, "rmse": 10.0, "mae": 7.0, "mape": 0.03
        }
    ]

    df_comp = evaluator.generate_comparison_report(results_list)
    assert len(df_comp) == 2
    assert df_comp.iloc[0]["model_name"] == "Random Forest"  # Rank 1
    assert os.path.exists(os.path.join(tmp_path, "reports", "model_comparison.csv"))
    assert os.path.exists(os.path.join(tmp_path, "reports", "model_comparison.md"))
