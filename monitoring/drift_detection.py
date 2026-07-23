"""
Data Drift Detection Engine for Sales Prediction System.
Compares numerical feature distributions of incoming production data against baseline training data
using 2-sample Kolmogorov-Smirnov (KS-test) and Wasserstein distance metrics.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from scipy.stats import ks_2samp, wasserstein_distance

from src.utils.io import save_json
from src.utils.logger import get_pipeline_logger

logger = get_pipeline_logger()

class DataDriftDetector:
    """
    Detects feature distribution drift between baseline training data and incoming inference data.
    """
    def __init__(self, p_value_threshold: float = 0.05):
        self.p_value_threshold = p_value_threshold

    def calculate_drift(
        self,
        df_baseline: pd.DataFrame,
        df_current: pd.DataFrame,
        num_features: List[str]
    ) -> Dict[str, Any]:
        """
        Calculates KS-statistic, p-value, and Wasserstein distance per numerical column.
        
        Returns:
            Dict[str, Any]: Drift audit report.
        """
        report: Dict[str, Any] = {
            "total_features_checked": 0,
            "drifted_feature_count": 0,
            "drift_detected": False,
            "feature_metrics": {}
        }

        valid_cols = [c for c in num_features if c in df_baseline.columns and c in df_current.columns]
        report["total_features_checked"] = len(valid_cols)

        for col in valid_cols:
            base_vals = df_baseline[col].dropna().values
            curr_vals = df_current[col].dropna().values

            if len(base_vals) < 5 or len(curr_vals) < 5:
                continue

            ks_stat, p_val = ks_2samp(base_vals, curr_vals)
            w_dist = float(wasserstein_distance(base_vals, curr_vals))
            is_drifted = bool(p_val < self.p_value_threshold)

            if is_drifted:
                report["drifted_feature_count"] += 1

            report["feature_metrics"][col] = {
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 4),
                "wasserstein_distance": round(w_dist, 4),
                "drift_detected": is_drifted
            }

        report["drift_detected"] = bool(report["drifted_feature_count"] > 0)
        logger.info(f"Drift Audit Complete. Total Features: {report['total_features_checked']}, Drifted Features: {report['drifted_feature_count']}")
        return report

    def save_drift_report(self, report: Dict[str, Any], output_path: str = "outputs/reports/drift_report.json") -> None:
        """Saves drift report to JSON file."""
        save_json(report, output_path)
